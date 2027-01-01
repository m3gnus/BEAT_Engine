# The large panels' touching pairs on the GPU, for the checked Metal solve.
#
# Every touching pair keeps its place in the stock singular pass, which writes each pair's blocks
# and then gathers them. For a pair with a large panel the kernel in BeatEngineMetalDuffyKernels.jl
# replaces the blocks with the finer rule's before the gather. Nothing is subtracted afterwards,
# unlike in `_beat_cpu_bm_apply_large_panel_singular!`, which corrects the finished system on the
# host and remains the path for everything this one does not cover.

const BEAT_METAL_TOUCHING_ENV = "BLAB_METAL_LARGE_PANEL_TOUCHING"
const _METAL_DUFFY_MAX_ORDER = 16
# One SIMD group per pair. Its lanes share the pair's points.
const _METAL_DUFFY_LANES = 32
# One command buffer stays below this many points: macOS ends one that runs too long.
const _METAL_DUFFY_LAUNCH_POINTS = 5.0e8

# The kernel's `Duffy`, field for field.
struct _MetalDuffyConfig
    pair_count::UInt32
    parts::UInt32
    order::UInt32
    kind::UInt32
    k::Float32
    inv_k::Float32
    signs::NTuple{6,Float32}
    node::NTuple{_METAL_DUFFY_MAX_ORDER,Float32}
    weight::NTuple{_METAL_DUFFY_MAX_ORDER,Float32}
end

const _metal_duffy_pipeline = Ref{Any}(nothing)

# `nothing` on a GPU whose SIMD groups are not `_METAL_DUFFY_LANES` wide.
function _metal_duffy_pipeline_for(device::MTL.MTLDevice)
    pipeline = lock(_metal_packed_cache_lock) do
        kept = _metal_duffy_pipeline[]
        kept !== nothing && kept.device == device && return kept.pipeline
        library = MTL.MTLLibrary(device, _METAL_DUFFY_SOURCE)
        made = MTL.MTLComputePipelineState(device, MTL.MTLFunction(library, "duffy_pairs"))
        _metal_duffy_pipeline[] = (; device, pipeline=made)
        made
    end
    return pipeline.threadExecutionWidth == _METAL_DUFFY_LANES &&
           pipeline.maxTotalThreadsPerThreadgroup >= _METAL_DUFFY_LANES ? pipeline : nothing
end

"""Whether `BLAB_METAL_LARGE_PANEL_TOUCHING` allows the GPU: `auto` (the default) or `cpu`."""
function metal_touching_on_gpu(value::AbstractString=get(ENV, BEAT_METAL_TOUCHING_ENV, "auto"))
    text = lowercase(strip(value))
    text in ("", "auto") && return true
    text == "cpu" && return false
    error("$BEAT_METAL_TOUCHING_ENV must be auto or cpu; got $(repr(value)).")
end

"""The pipeline that integrates this plan's touching pairs, or `nothing` when the host must."""
function _metal_duffy_plan_pipeline(plan, near_static, ::Type{T}) where {T}
    plan === nothing && return nothing
    metal_touching_on_gpu() && T === Float32 && near_static === nothing &&
        maximum(_large_panel_singular_order_set(plan)) <= _METAL_DUFFY_MAX_ORDER || return nothing
    return _metal_duffy_pipeline_for(Metal.device())
end

# One touching pair, in the order of its singular cache. `corners` holds the vertices of both
# panels, the shared ones first, two bits each.
struct MetalTouchingPair
    test::Int32
    trial::Int32
    kind::Int32
    corners::UInt32
end

# Keyed by the singular cache's mutable Ref, so the list lives as long as that cache.
const _metal_touching_pairs = WeakKeyDict{Any,Vector{MetalTouchingPair}}()

# The vertices in the order of `duffy_rule`'s points: those with weights 1 - X, X - Y and Y.
function _metal_duffy_corners(kind, shared)
    kind === :coincident && return Int.(shared)
    kind === :edge_adjacent && return (shared[1], shared[2], 6 - shared[1] - shared[2])
    return ((1, 2, 3), (2, 1, 3), (3, 2, 1))[shared[1]]
end

function _metal_touching_pairs_for(mesh::BoundaryMesh{T}, cache::MetalSingularCorrectionCache, transform) where {T}
    lock(_metal_packed_cache_lock) do
        get!(_metal_touching_pairs, cache.gather_tables) do
            map(Array(cache.test_indices), Array(cache.trial_indices)) do test, trial
                info = transform.label === :identity ? adjacency_info(mesh.faces[test], mesh.faces[trial]) :
                    geometric_adjacency_info(mesh.face_vertices[test],
                        reflect_vertices(transform, mesh.face_vertices[trial]); tolerance=T(1e-8))
                corners = (_metal_duffy_corners(info.kind, info.test_vertices)..., _metal_duffy_corners(info.kind, info.trial_vertices)...)
                MetalTouchingPair(test, trial, singular_kind_code(info.kind),
                    sum(UInt32(corner - 1) << (2(i - 1)) for (i, corner) in enumerate(corners)))
            end
        end
    end
end

_release_metal_touching_pairs!(cache) =
    (lock(() -> delete!(_metal_touching_pairs, cache.gather_tables), _metal_packed_cache_lock); nothing)

# The launches of one pass: (order, kind, the pairs' (position, test, trial, corners), zero-based).
function _metal_duffy_launches(plan::LargePanelPlan, pairs::Vector{MetalTouchingPair})
    groups = Dict{Tuple{Int,Int},Vector{NTuple{4,UInt32}}}()
    for (position, pair) in enumerate(pairs)
        plan.panel_orders[pair.test] == 0 && plan.panel_orders[pair.trial] == 0 && continue
        order = max(plan.singular_orders[pair.test], plan.singular_orders[pair.trial])
        push!(get!(() -> NTuple{4,UInt32}[], groups, (order, Int(pair.kind))),
            (UInt32(position - 1), UInt32(pair.test - 1), UInt32(pair.trial - 1), pair.corners))
    end
    launches = Tuple{Int,Int,Vector{NTuple{4,UInt32}}}[]
    for (order, kind) in sort!(collect(keys(groups)))
        size = max(1, floor(Int, _METAL_DUFFY_LAUNCH_POINTS / ((6, 5, 2)[kind] * order^4)))
        append!(launches, [(order, kind, part) for part in Iterators.partition(groups[(order, kind)], size)])
    end
    return launches
end

"""Replace the blocks of the touching pairs that have a large panel. Returns the buffers to free once the GPU is done."""
function _launch_metal_duffy_pairs!(lhs_values, rhs_values, touching, regular_cache, cache, k::Float32, signs, part_count)
    (; pipeline, plan, mesh, transform) = touching
    packed = _metal_packed_pair_tables_for(regular_cache)
    vertices4 = _metal_fused_singular_tables_for(regular_cache, cache).vertices4
    queue = Metal.global_queue(Metal.device())
    padded(values) = ntuple(i -> i <= length(values) ? Float32(values[i]) : 0.0f0, _METAL_DUFFY_MAX_ORDER)
    lists = Any[]
    for (order, kind, list) in _metal_duffy_launches(plan, _metal_touching_pairs_for(mesh, cache, transform))
        nodes, weights = gauss_rule_1d(Float64, order)
        push!(lists, MtlArray(list))
        _metal_source_launch!(queue, pipeline, (_METAL_DUFFY_LANES * length(list), 1), (_METAL_DUFFY_LANES, 1),
            lhs_values, rhs_values, lists[end], cache.jac_scales, cache.normal_products, vertices4, packed.normals4, packed.curls4,
            _MetalDuffyConfig(cache.pair_count, part_count, order, kind, k, inv(k), signs, padded(nodes), padded(weights)))
        length(list) * (6, 5, 2)[kind] * order^4 > _METAL_DUFFY_LAUNCH_POINTS / 4 && Metal.flush!(queue)
    end
    return lists
end
