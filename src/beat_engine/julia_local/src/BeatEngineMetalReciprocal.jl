# Opt-in reciprocal tiles for the fused Burton-Miller assembly: every pair of panels is
# evaluated once and serves both directions.
#
# The stock kernels visit all F x F ordered pairs. Here the panels are cut into tiles and
# only tile pairs (i, j) with i <= j are visited. The kernels are in
# BeatEngineMetalReciprocalKernels.jl. A tile pair without sources, whose tiles share no
# node, writes both directions in one pass. Any other pair of tiles gathers each direction
# separately, and the right-hand side only where a tile has a source.
#
# The corrections of large panels (BeatEngineMetalLargePanels.jl) are evaluated once for both
# directions too, by kernels of the same source.
#
# The singular pass, symmetry weights and identity blocks are the stock ones. Sums are
# taken in another order than in the stock kernels, so the results differ by rounding.

using Metal: MTL

const BEAT_METAL_RECIPROCAL_ENV = "BLAB_METAL_RECIPROCAL_TILES"
const _METAL_RECIPROCAL_TILE = 512
const _METAL_RECIPROCAL_MIN_TILE = 32
const _METAL_RECIPROCAL_GROUP = (16, 8)
# Slots in a tile's pair scratch: twelve float4 per pair.
const _METAL_RECIPROCAL_SLOTS = 12

"""Tile size from `BLAB_METAL_RECIPROCAL_TILES`: `auto` (the default), `off` (0), or a size for measurement."""
function metal_reciprocal_tile_setting(value::AbstractString=get(ENV, BEAT_METAL_RECIPROCAL_ENV, "auto"))
    text = lowercase(strip(value))
    text in ("", "auto") && return _METAL_RECIPROCAL_TILE
    text == "off" && return 0
    size = tryparse(Int, text)
    size !== nothing && _METAL_RECIPROCAL_MIN_TILE <= size <= _METAL_RECIPROCAL_TILE || error(
        "$BEAT_METAL_RECIPROCAL_ENV must be auto, off, or a tile size from $_METAL_RECIPROCAL_MIN_TILE to " *
        "$_METAL_RECIPROCAL_TILE; got $(repr(value)).",
    )
    return size
end

"""The tile size for this assembly, or 0 when the stock kernels must run.

The tiles integrate with the 6-point rule over the whole mesh, and a large panel's finer rule is
added to that as in the stock kernels. They have no near correction; a frequency that needs it is
assembled by the stock kernels.
"""
function _metal_reciprocal_tile_size(cache::MetalRegularAssemblyCache{T}, drive_count::Int, near_static) where {T}
    T === Float32 && cache.rule_count == 6 && near_static === nothing || return 0
    length(cache.element_indices) == cache.face_count > 0 || return 0
    tile = metal_reciprocal_tile_setting()
    tile == 0 && return 0
    tile = min(tile, max(cache.face_count, _METAL_RECIPROCAL_MIN_TILE))
    # The same memory budget as the stock pair scratch, and 32-bit indices in the kernels.
    budget = parse(Float64, get(ENV, "BLAB_METAL_GATHER_BUDGET_MB", "512")) * 1e6
    tile = min(tile, _metal_reciprocal_budget_tile(budget, cache.p1_dof_count, drive_count),
        typemax(Int32) ÷ (cache.p1_dof_count * drive_count))
    fits = Int64(cache.p1_dof_count)^2 <= typemax(Int32) && Int64(cache.dp0_dof_count) * drive_count <= typemax(Int32)
    return fits && tile >= _METAL_RECIPROCAL_MIN_TILE ? tile : 0
end

# The largest tile whose pair scratch and right-hand-side partials (nodes x tile x drives) fit
# the budget. The partials alone never push it below the smallest tile, because falling back
# to the stock kernels would not save memory.
function _metal_reciprocal_budget_tile(budget::Float64, nodes::Int, drive_count::Int)
    pairs = _METAL_RECIPROCAL_SLOTS * sizeof(_MetalFloat4)
    partials = Float64(nodes) * drive_count * sizeof(ComplexF32)
    alone = floor(Int, sqrt(budget / pairs))
    both = floor(Int, (sqrt(partials^2 + 4pairs * budget) - partials) / 2pairs)
    return max(both, min(alone, _METAL_RECIPROCAL_MIN_TILE))
end

# The kernels' `Tile`, field for field.
struct _MetalTileConfig
    size::UInt32
    a0::UInt32
    b0::UInt32
    faces::UInt32
    skip::UInt32
    add::UInt32
    k::Float32
    inv_k::Float32
    signs::NTuple{6,Float32}
    rule::NTuple{18,Float32}
    a_nodes::UInt32
    b_nodes::UInt32
    p1_count::UInt32
    drive_count::UInt32
    dp0_count::UInt32
end

struct MetalTileKernels
    device::MTL.MTLDevice
    quiet_identity::MTL.MTLComputePipelineState
    quiet_image::MTL.MTLComputePipelineState
    driven_identity::MTL.MTLComputePipelineState
    driven_image::MTL.MTLComputePipelineState
    quiet_panels::MTL.MTLComputePipelineState
    driven_panels::MTL.MTLComputePipelineState
    gather_matrix::MTL.MTLComputePipelineState
    gather_rhs::MTL.MTLComputePipelineState
    gather_both::MTL.MTLComputePipelineState
end

const _metal_tile_kernels = Ref{Union{Nothing,MetalTileKernels}}(nothing)

function _metal_tile_kernels_for(device::MTL.MTLDevice)
    lock(_metal_packed_cache_lock) do
        kernels = _metal_tile_kernels[]
        kernels !== nothing && kernels.device == device && return kernels
        library = MTL.MTLLibrary(device, _METAL_RECIPROCAL_SOURCE)
        pipelines = map(fieldnames(MetalTileKernels)[2:end]) do name
            pipeline = MTL.MTLComputePipelineState(device, MTL.MTLFunction(library, String(name)))
            pipeline.maxTotalThreadsPerThreadgroup >= prod(_METAL_RECIPROCAL_GROUP) ||
                error("This GPU cannot run the reciprocal tile kernel $name. Set $BEAT_METAL_RECIPROCAL_ENV=off.")
            pipeline
        end
        return _metal_tile_kernels[] = MetalTileKernels(device, pipelines...)
    end
end

mutable struct MetalReciprocalTables
    const gather::MetalFusedGatherTables
    const rows       # MtlArray{UInt32}: `_metal_tile_slots` for the test side
    const columns    # MtlArray{UInt32}: the same for the trial side
    const disjoint::BitMatrix    # [i, j]: tiles i and j share no node
    # Kept between assemblies: kernels run slower into a newly allocated buffer. An assembly
    # takes it while it runs, so two at once never share it.
    scratch::Any
end

# Keyed by the cache's mutable Ref, like the packed geometry tables.
const _metal_reciprocal_tables = WeakKeyDict{Any,MetalReciprocalTables}()

# Per node: where its entries start and stop (zero-based), then the entries. An entry is the
# scratch offset of one panel corner, so a row entry plus a column entry is a slot.
function _metal_tile_slots(offsets::Vector{Int32}, incident::Vector{Int32}, tile::Int, row::Bool)
    nodes = length(offsets) - 1
    slots = Vector{UInt32}(undef, 2nodes + length(incident))
    for node in 1:nodes
        slots[2node - 1] = 2nodes + offsets[node] - 1
        slots[2node] = 2nodes + offsets[node + 1] - 1
    end
    for (index, packed) in enumerate(incident)
        panel, corner = Int(packed) >> 2, (Int(packed) & 3) - 1
        slots[2nodes + index] = row ? panel + tile^2 * corner : tile * panel + 3tile^2 * corner
    end
    return slots
end

function _metal_reciprocal_tables_for(cache::MetalRegularAssemblyCache, tile::Int)
    lock(_metal_packed_cache_lock) do
        tables = get(_metal_reciprocal_tables, cache.gather_tables, nothing)
        tables !== nothing && tables.gather.chunk_size == tile && return tables
        tables === nothing || _free_metal_reciprocal_tables!(tables)
        gather = _metal_chunk_gather_tables(cache, tile)
        offsets, incident, nodes = Array(gather.inc_offsets), Array(gather.inc_packed), Array(gather.chunk_nodes)
        members = [BitSet(view(nodes, gather.chunk_node_offsets[i]:(gather.chunk_node_offsets[i + 1] - 1)))
                   for i in 1:gather.chunk_count]
        return _metal_reciprocal_tables[cache.gather_tables] = MetalReciprocalTables(
            gather, MtlArray(_metal_tile_slots(offsets, incident, tile, true)),
            MtlArray(_metal_tile_slots(offsets, incident, tile, false)), isdisjoint.(members, permutedims(members)), nothing,
        )
    end
end

function _free_metal_reciprocal_tables!(tables::MetalReciprocalTables)
    _free_metal_fused_gather_tables!(tables.gather)
    Metal.unsafe_free!(tables.rows)
    Metal.unsafe_free!(tables.columns)
    tables.scratch === nothing || Metal.unsafe_free!(tables.scratch)
    tables.scratch = nothing
    return nothing
end

function _release_metal_reciprocal_tables!(cache::MetalRegularAssemblyCache)
    tables = lock(() -> pop!(_metal_reciprocal_tables, cache.gather_tables, nothing), _metal_packed_cache_lock)
    tables === nothing || _free_metal_reciprocal_tables!(tables)
    return nothing
end

function _take_metal_reciprocal_scratch!(tables::MetalReciprocalTables)
    scratch = lock(_metal_packed_cache_lock) do
        kept, tables.scratch = tables.scratch, nothing
        kept
    end
    return scratch === nothing ?
        MtlArray{_MetalFloat4}(undef, _METAL_RECIPROCAL_SLOTS * tables.gather.chunk_size^2) : scratch
end

function _return_metal_reciprocal_scratch!(tables::MetalReciprocalTables, scratch)
    spare = lock(_metal_packed_cache_lock) do
        tables.scratch === nothing || return scratch
        tables.scratch = scratch
        nothing
    end
    spare === nothing || Metal.unsafe_free!(spare)
    return nothing
end

_metal_bind!(encoder, array::MtlArray, index::Int) = MTL.set_buffer!(encoder, array.data[], array.offset, index)
function _metal_bind!(encoder, value, index::Int)
    reference = Ref(value)
    GC.@preserve reference MTL.set_bytes!(encoder, Base.unsafe_convert(Ptr{Cvoid}, reference), sizeof(value), index)
end

# One dispatch of a source-compiled kernel into Metal.jl's open batch, so it keeps its order
# with the `@metal` launches around it. The batch holds the buffers until the GPU is done.
# The pool frees Metal's temporary objects, as Metal.jl does in its own launches.
Metal.@autoreleasepool function _metal_source_launch!(queue, pipeline::MTL.MTLComputePipelineState, grid, group, arguments...)
    encoder = Metal.compute_encoder(queue)
    try
        Metal.set_pipeline!(queue, encoder, pipeline)
        foreach((index, argument) -> _metal_bind!(encoder, argument, index), 1:length(arguments), arguments)
        MTL.dispatchThreads!(encoder, MTL.MTLSize(grid..., 1), MTL.MTLSize(group..., 1))
    catch
        Metal.end_encoder!(queue)
        rethrow()
    end
    Metal.record_operation!(queue, arguments...)
    Metal.maybe_autoflush!(queue)
    return nothing
end
_metal_tile_launch!(queue, pipeline, width::Int, height::Int, arguments...) =
    _metal_source_launch!(queue, pipeline, (width, height), _METAL_RECIPROCAL_GROUP, arguments...)

# The tile pair (i, j) for one symmetry transform. Only the right-hand-side gather reads `drive_count`.
function _metal_tile_config(cache::MetalRegularAssemblyCache, packed, gather, k::Float32, i::Int, j::Int, skip, add::Bool, signs;
                            drive_count::Int=0)
    tile, nodes = gather.chunk_size, gather.chunk_node_offsets
    return _MetalTileConfig(tile, (i - 1) * tile, (j - 1) * tile, cache.face_count, skip, add, k, inv(k), signs, packed.rule,
        nodes[i] - 1, nodes[j] - 1, cache.p1_dof_count, drive_count, cache.dp0_dof_count)
end

# Adds the corrections of large panels to the scratch of the tile pair (i, j), both directions at
# once. `queued` is the point pairs in the open command buffer, kept over the tile pairs. A pair
# of points counts once, as it is evaluated once; of a tile paired with itself the kernel skips
# nearly half of them. The other tile launches have few and are not counted.
function _launch_metal_large_panel_tile!(queue, pipeline, blocks, packed, cache::MetalRegularAssemblyCache, gather,
                                         tables, k::Float32, transforms, i::Int, j::Int,
                                         queued::Base.RefValue{Float64}=Ref(0.0))
    tile = gather.chunk_size
    a, b = (((index - 1) * tile + 1):min(index * tile, cache.face_count) for index in (i, j))
    points(start, count) = Float64(sum(@view tables.point_counts[start:(start + count - 1)]))
    for (b_start, b_count, a_start, a_count) in _metal_large_panel_spans(tables, first(b), length(b), a),
        (offsets, trials, skip, signs...) in transforms
        submit, queued[] = _metal_queue_points(queued[], points(a_start, a_count) * points(b_start, b_count),
            _METAL_LARGE_PANEL_LAUNCH_POINT_PAIRS)
        submit && Metal.flush!(queue)
        config = _metal_tile_config(cache, packed, gather, k, i, j, _metal_large_panel_skip_mode(tables, skip), true, signs)
        _metal_tile_launch!(queue, pipeline, a_count, b_count,
            blocks, tables.points4, packed.normals4, cache.areas, packed.curls4, cache.faces,
            gather.elements, offsets, trials, config, tables.coords4, tables.offsets,
            (UInt32(a_start - first(a)), UInt32(b_start - first(b))))
    end
    return nothing
end

"""Assemble the regular pairs into `lhs` and `rhs_partial` with reciprocal tiles.

`transforms` is `_launch_metal_fused_pair_kernels!`'s. `q_values` is the host copy of the
drives, which decides the tiles that need a right-hand side. `panel_tables` adds the finer
rules of large panels (BeatEngineMetalLargePanels.jl) to the tile pairs that have one.
"""
function _launch_metal_reciprocal_tiles!(lhs, rhs_partial, q_neumann, q_values, cache::MetalRegularAssemblyCache, k::Float32,
                                         transforms, tables::MetalReciprocalTables, blocks, panel_tables=nothing)
    queue = Metal.global_queue(Metal.device())
    kernels = _metal_tile_kernels_for(Metal.device())
    packed = _metal_packed_pair_tables_for(cache)
    gather = tables.gather
    tile, tile_count, nodes = gather.chunk_size, gather.chunk_count, gather.chunk_node_offsets
    face_count = cache.face_count
    element_dp0 = Array(cache.element_dp0_dofs)
    driven = [any(!iszero(q_values[element_dp0[cache.element_indices[position]], drive])
                  for position in ((i - 1) * tile + 1):min(i * tile, face_count), drive in axes(q_values, 2))
              for i in 1:tile_count]
    # A finer rule always has more points than the base rule.
    large = [panel_tables !== nothing && any(!=(cache.rule_count), view(panel_tables.point_counts, ((i - 1) * tile + 1):min(i * tile, face_count)))
             for i in 1:tile_count]
    queued = Ref(0.0)
    for i in 1:tile_count, j in i:tile_count
        a_panels, b_panels = min(tile, face_count - (i - 1) * tile), min(tile, face_count - (j - 1) * tile)
        a_nodes, b_nodes = nodes[i + 1] - nodes[i], nodes[j + 1] - nodes[j]
        source = driven[i] || driven[j]
        both = !source && tables.disjoint[i, j]
        local config
        for (index, (offsets, trials, skip, signs...)) in enumerate(transforms)
            config = _metal_tile_config(cache, packed, gather, k, i, j, skip, index > 1, signs; drive_count=size(q_neumann, 2))
            pipeline = source ? (index == 1 ? kernels.driven_identity : kernels.driven_image) :
                       (index == 1 ? kernels.quiet_identity : kernels.quiet_image)
            _metal_tile_launch!(queue, pipeline, a_panels, b_panels,
                blocks, packed.points4, packed.normals4, cache.areas, packed.curls4, cache.faces,
                gather.elements, offsets, trials, config)
        end
        if large[i] || large[j]
            _launch_metal_large_panel_tile!(queue, source ? kernels.driven_panels : kernels.quiet_panels,
                blocks, packed, cache, gather, panel_tables, k, transforms, i, j, queued)
        end
        if both
            _metal_tile_launch!(queue, kernels.gather_both, a_nodes, b_nodes,
                blocks, lhs, gather.chunk_nodes, tables.rows, tables.columns, config)
            continue
        end
        for reverse in UInt32(0):UInt32(i != j)
            _metal_tile_launch!(queue, kernels.gather_matrix, a_nodes, b_nodes,
                blocks, lhs, gather.chunk_nodes, gather.inc_offsets, gather.inc_packed, config, reverse)
            driven[reverse == 0 ? j : i] || continue
            _metal_tile_launch!(queue, kernels.gather_rhs, reverse == 0 ? a_nodes : b_nodes, reverse == 0 ? b_panels : a_panels,
                blocks, rhs_partial, gather.chunk_nodes, gather.inc_offsets, gather.inc_packed, config, reverse,
                gather.elements, cache.element_dp0_dofs, q_neumann)
        end
    end
    return nothing
end
