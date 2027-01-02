# Run on Metal hardware under julia_metal (scripts/qualify_accelerator.py); unavailable hardware
# must not certify this gate. Reciprocal tiles against the stock kernels and CPU Float64, for the
# assembled system itself.
using Test, StaticArrays, LinearAlgebra
import Metal
include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "large_panel_test_helpers.jl"))
const Core_ = BeatEngineCore

@test Metal.functional()

relative(a, b) = norm(a - b) / norm(b)
const TILES = Core_.BEAT_METAL_RECIPROCAL_ENV

"""The quarter fixture, in metres; raised above the floor for `ground`."""
function fixture(::Type{T}, mode) where {T}
    mesh = load_gmsh22_with_tags(joinpath(@__DIR__, "..", "test_meshes", "sample_quarter.msh"), T(0.001))
    lift = mode === :ground ? SVector{3,T}(0, 0.3, 0) : zero(SVector{3,T})
    return BoundaryMesh([v + lift for v in mesh.vertices], mesh.faces, mesh.physical_tags)
end

function setup(mode; order=4, T=Float32, mesh=fixture(T, mode))
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    rule = triangle_rule(T, order)
    return (; mesh, p1, dp0, rule, mode, singular=build_singular_correction_cache(mesh, 4),
        ipp=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
        ipq=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
end
metal_cache(s) = build_metal_regular_assembly_cache(s.mesh, s.p1, s.dp0, s.rule; singular_order=4, symmetry_mode=s.mode)

function metal_system(s, cache, q, k; kwargs...)
    system = assemble_burton_miller_neumann_system_metal(s.mesh, s.p1, s.dp0, q, k, s.rule; device_cache=cache,
        singular_cache=s.singular, identity_p1_p1=s.ipp, identity_p1_dp0=s.ipq, singular_order=4, symmetry_mode=s.mode, kwargs...)
    host = Core_.metal_host_burton_miller_system(system)
    result = (matrix=copy(host.matrix), rhs=copy(host.rhs), mode=system.assembly_mode, pairs=system.regular_pairs)
    release_metal_burton_miller_system!(system)
    return result
end

"""Two drives: one on the first panels only, one spread thinly, so that most tile pairs have no source."""
function sparse_drives(count)
    q = zeros(ComplexF32, count, 2)
    for i in 1:20
        q[i, 1] = complex(sin(0.7f0i), cos(0.4f0i))
    end
    q[count, 2] = 1f0 - 2f0im
    return q
end
full_drives(count) = ComplexF32[complex(sin(0.7f0i), cos(0.4f0i * j)) for i in 1:count, j in 1:3]

const K = Float32(2pi * 4000 / 343)

@testset "tiles equal the stock assembly: $mode" for mode in (:off, :x, :xy, :ground)
    s, double = setup(mode), setup(mode; T=Float64)
    count = s.dp0.global_dof_count
    for q in (sparse_drives(count), full_drives(count), zeros(ComplexF32, count, 1)), storage in ("shared", "private")
        withenv("BLAB_METAL_OPERATOR_STORAGE" => storage) do
            reference = assemble_burton_miller_neumann_system_cpu(double.mesh, double.p1, double.dp0, ComplexF64.(q), Float64(K), double.rule;
                identity_p1_p1=double.ipp, identity_p1_dp0=double.ipq, singular_order=4, singular_cache=double.singular, symmetry_mode=mode)
            cache = metal_cache(s)
            stock = metal_system(s, cache, q, K)
            @test stock.mode === :metal_fused_burton_miller
            for tile in ("32", "100", "auto")
                tiles = withenv(() -> metal_system(s, cache, q, K; reciprocal_tiles=true), TILES => tile)
                @test tiles.mode === :metal_reciprocal_burton_miller
                @test tiles.pairs == stock.pairs
                @test relative(tiles.matrix, stock.matrix) < 2e-6
                @test relative(tiles.matrix, reference.matrix) < 1.5 * relative(stock.matrix, reference.matrix) + 1e-7
                # Columns of a zero drive stay exactly zero.
                for drive in axes(q, 2)
                    if iszero(view(q, :, drive))
                        @test iszero(tiles.rhs[:, drive])
                    else
                        @test relative(tiles.rhs[:, drive], stock.rhs[:, drive]) < 2e-6
                    end
                end
            end
            release_metal_regular_assembly_cache!(cache)
        end
    end
end

# An ellipsoid with large panels on one half only, standing on the ground where there is one.
large_panel_setup(mode; T=Float32) = setup(mode; T, mesh=_large_panel_sphere(T; symmetry=mode === :ground ? :standing : mode, level=3))
large_panel_wavenumbers(s) = (Float32(_large_panel_mixed_k(s.mesh)), Float32(28 / maximum(LargePanelRules(s.mesh).max_edges)))
ENV["BLAB_BEAT_LARGE_PANEL_KH"] = "6"

@testset "tiles with large panels equal the stock assembly: $mode" for mode in (:off, :x, :xy, :ground, :x_ground)
    s, double = large_panel_setup(mode), large_panel_setup(mode; T=Float64)
    count = s.dp0.global_dof_count
    cache = metal_cache(s)
    q = [sparse_drives(count) full_drives(count) zeros(ComplexF32, count, 1)]
    for k in large_panel_wavenumbers(s)
        plan = large_panel_plan(LargePanelRules(s.mesh, 4), k)
        reference = assemble_burton_miller_neumann_system_cpu(double.mesh, double.p1, double.dp0, ComplexF64.(q), Float64(k), double.rule;
            identity_p1_p1=double.ipp, identity_p1_dp0=double.ipq, singular_order=4, singular_cache=double.singular, symmetry_mode=mode,
            large_panels=large_panel_plan(LargePanelRules(double.mesh, 4), Float64(k)))
        plain = metal_system(s, cache, q, k)
        for gpu_touching_panels in (false, true), storage in ("shared", "private")
            withenv("BLAB_METAL_OPERATOR_STORAGE" => storage) do
                stock = metal_system(s, cache, q, k; large_panels=plan, gpu_touching_panels)
                @test relative(plain.matrix, stock.matrix) > 1e-4   # the finer rules matter here
                for tile in ("32", "100", "auto")
                    tiles = withenv(() -> metal_system(s, cache, q, k; large_panels=plan, gpu_touching_panels, reciprocal_tiles=true), TILES => tile)
                    @test (stock.mode, tiles.mode) === (:metal_fused_burton_miller, :metal_reciprocal_burton_miller)
                    @test tiles.pairs == stock.pairs
                    @test relative(tiles.matrix, stock.matrix) < 2e-6
                    @test relative(tiles.matrix, reference.matrix) < 1.5 * relative(stock.matrix, reference.matrix) + 1e-7
                    @test all(drive -> relative(tiles.rhs[:, drive], stock.rhs[:, drive]) < 2e-6, 1:5)
                    @test iszero(tiles.rhs[:, 6])
                end
            end
        end
    end
    release_metal_regular_assembly_cache!(cache)
end

# The assembly's own list: the identity, then each image.
panel_transforms(cache) = Any[(cache.vertex_offsets, cache.incident_elements, Int32(0), 1f0, 1f0, 1f0, 1f0, 1f0, 1f0);
    [(c.pair_offsets, c.trial_indices, Int32(1), Float32.(x.signs)..., Float32.(x.determinant .* x.signs)...)
     for (x, c) in zip(cache.image_transforms, cache.image_singular_caches)]]

"""One tile pair's corrections alone: (re and im forward, re and im reverse) x panel of A x panel of B x slot.

Without `driven` the right-hand-side slots 10 to 12 start at 7, so that any write to them shows.
"""
function tile_correction(cache, gather, panel_tables, k, transforms, i, j; driven=true, queued=Ref(0.0))
    tile, kernels = gather.chunk_size, Core_._metal_tile_kernels_for(Metal.device())
    start(value) = Core_._metal_float4(value, value, value, value)
    blocks = Metal.MtlArray([fill(start(0f0), 9 * tile^2); fill(start(driven ? 0f0 : 7f0), 3 * tile^2)])
    Core_._launch_metal_large_panel_tile!(Metal.global_queue(Metal.device()), driven ? kernels.driven_panels : kernels.quiet_panels,
        blocks, Core_._metal_packed_pair_tables_for(cache), cache, gather, panel_tables, k, transforms, i, j, queued)
    Metal.synchronize()
    return reshape(collect(reinterpret(Float32, Array(blocks))), 4, tile, tile, 12)
end

"""The stock kernel's corrections with the trial panels in tile `j`, as test panel x trial panel x slot."""
function stock_correction(cache, gather, panel_tables, k, transforms, j)
    tile, count = gather.chunk_size, length(cache.element_indices)
    blocks = Metal.zeros(Float32, 24 * count * tile)
    Core_._launch_metal_large_panel_kernels!(blocks, Core_._metal_packed_pair_tables_for(cache), cache, gather, panel_tables, k, transforms,
        (j - 1) * tile + 1, min(tile, count - (j - 1) * tile), Int32(count * tile), Core_._metal_atomic_tile()...)
    Metal.synchronize()
    x = reshape(Array(blocks), count, tile, 24)
    return complex.(x[:, :, [1:9; 19:21]], x[:, :, [10:18; 22:24]])
end

@testset "the tiles' corrections are the stock kernel's, pair by pair: $mode" for mode in (:off, :x, :xy, :ground, :x_ground)
    s = large_panel_setup(mode)
    cache, tile = metal_cache(s), 100
    gather, transforms = Core_._metal_reciprocal_tables_for(cache, tile).gather, panel_transforms(cache)
    tiles, count = gather.chunk_count, length(cache.element_indices)
    @test tiles > 1 && count % tile != 0
    for (number, k) in enumerate(large_panel_wavenumbers(s)), host_touching in (true, false)
        plan = large_panel_plan(LargePanelRules(s.mesh, 4), k)
        @test length(unique(plan.panel_orders)) > 2 || number == 2
        tables = Core_._metal_large_panel_tables(plan, s.rule, cache.element_indices; host_touching)
        stock = [stock_correction(cache, gather, tables, k, transforms, j) for j in 1:tiles]
        # Matrix and right-hand-side slots differ in size, so each has its own scale.
        largest(slots) = maximum(maximum(abs, x[:, :, slots]) for x in stock)
        scale = reshape([fill(largest(1:9), 9); fill(largest(10:12), 3)], 1, 1, 12)
        panels(i) = ((i - 1) * tile + 1):min(i * tile, count)
        for i in 1:tiles, j in i:tiles
            driven, quiet = (tile_correction(cache, gather, tables, k, transforms, i, j; driven) for driven in (true, false))
            na, nb = length(panels(i)), length(panels(j))
            forward, reverse = (complex.(driven[2c - 1, 1:na, 1:nb, :], driven[2c, 1:na, 1:nb, :]) for c in 1:2)
            # The reverse matrix block is stored transposed.
            want = permutedims(stock[i][panels(j), 1:na, :], (2, 1, 3))[:, :, [1, 4, 7, 2, 5, 8, 3, 6, 9, 10, 11, 12]]
            # On the diagonal a pair is stored once, with the lower-numbered panel as the test panel of `forward`.
            used(a, b) = i != j || a <= b
            mask = [used(a, b) for a in 1:na, b in 1:nb]
            @test maximum(abs, mask .* (forward .- stock[j][panels(i), 1:nb, :]) ./ scale) < 1e-5
            @test maximum(abs, mask .* (reverse .- want) ./ scale) < 1e-5
            @test all(iszero, .!mask .* forward) && all(iszero, .!mask .* reverse)
            # Without a source the right-hand-side slots are left alone.
            @test all(==(7f0), quiet[:, :, :, 10:12])
            @test maximum(abs, quiet[:, :, :, 1:9] .- driven[:, :, :, 1:9]) < 1e-5 * scale[1]
        end
        Core_._release_metal_large_panel_tables!(tables)
    end
    release_metal_regular_assembly_cache!(cache)
end

@testset "the finer rules go to the tile pairs with a large panel, and split launches change nothing" begin
    s = large_panel_setup(:x)
    cache, k = metal_cache(s), first(large_panel_wavenumbers(s))
    plan = large_panel_plan(LargePanelRules(s.mesh, 4), k)
    tables = Core_._metal_large_panel_tables(plan, s.rule, cache.element_indices)
    gather = Core_._metal_reciprocal_tables_for(cache, 32).gather
    large(tile) = any(!=(0), plan.panel_orders[((tile - 1) * 32 + 1):(tile * 32)])
    with, without = findall(large, 1:gather.chunk_count), findall(!large, 1:gather.chunk_count)
    @test length(with) > 1 && !isempty(without)
    transforms = panel_transforms(cache)
    scratch(panel_tables, i, j; kwargs...) = tile_correction(cache, gather, panel_tables, k, transforms, i, j; kwargs...)
    # Only scheduling sees these inflated costs; both launches use the same points.
    counts = fill(10_000, length(cache.element_indices))
    split = Core_.MetalLargePanelTables(tables.points4, tables.coords4, tables.offsets, counts, sum(counts), true)
    @test length(Core_._metal_large_panel_spans(split, 33, 32, 1:32)) > 2
    limit = Core_._METAL_LARGE_PANEL_LAUNCH_POINT_PAIRS
    @test Core_._metal_queue_points(0.6limit, 0.4limit, limit) == (false, limit)
    @test Core_._metal_queue_points(0.6limit, 0.5limit, limit) == (true, 0.5limit)
    for (i, j) in ((with[1], with[1]), (with[1], with[2]), minmax(with[1], without[1]))
        expected = scratch(tables, i, j)
        @test !iszero(expected)
        @test scratch(split, i, j) == expected
    end
    @test iszero(scratch(tables, without[1], without[end]))
    # A launch serves both directions and evaluates each pair of points once, so it counts once.
    queued, points = Ref(0.0), tile -> sum(tables.point_counts[((tile - 1) * 32 + 1):(tile * 32)])
    scratch(tables, with[1], with[2]; queued)
    @test queued[] == length(transforms) * points(with[1]) * points(with[2])
    Core_._release_metal_large_panel_tables!(tables)
    release_metal_regular_assembly_cache!(cache)
end

@testset "every kind of tile pair is exercised" begin
    s = setup(:off)
    cache = metal_cache(s)
    tables = Core_._metal_reciprocal_tables_for(cache, 32)
    tiles = tables.gather.chunk_count
    @test tiles == cld(length(s.mesh.faces), 32)
    pairs = [(i, j) for i in 1:tiles for j in (i + 1):tiles]
    @test any(((i, j),) -> tables.disjoint[i, j], pairs) && any(((i, j),) -> !tables.disjoint[i, j], pairs)
    @test !any(i -> tables.disjoint[i, i], 1:tiles)
    nodes(i) = Set(node for face in s.mesh.faces[((i - 1) * 32 + 1):min(32i, end)] for node in face)
    @test all(((i, j),) -> tables.disjoint[i, j] == isdisjoint(nodes(i), nodes(j)), pairs)
    release_metal_regular_assembly_cache!(cache)
end

@testset "a frequency the tiles cannot do runs the stock kernels, unchanged" begin
    for order in (1, 2)
        s = setup(:off; order)
        q = sparse_drives(s.dp0.global_dof_count)
        cache = metal_cache(s)
        stock = metal_system(s, cache, q, K)
        asked = metal_system(s, cache, q, K; reciprocal_tiles=true)
        @test asked.mode === :metal_fused_burton_miller
        @test asked.matrix == stock.matrix && asked.rhs == stock.rhs
        release_metal_regular_assembly_cache!(cache)
    end
    s = setup(:off)
    cache = metal_cache(s)
    q = sparse_drives(s.dp0.global_dof_count)
    off = withenv(() -> metal_system(s, cache, q, K; reciprocal_tiles=true), TILES => "off")
    @test off.mode === :metal_fused_burton_miller
    # Too little scratch memory for even the smallest tile.
    small = withenv(() -> metal_system(s, cache, q, K; reciprocal_tiles=true), "BLAB_METAL_GATHER_BUDGET_MB" => "0.1")
    @test small.mode === :metal_fused_burton_miller
    @test small.matrix == off.matrix
    release_metal_regular_assembly_cache!(cache)
end

@testset "scratch is reused, and concurrent assemblies never share it" begin
    s = setup(:xy)
    q = full_drives(s.dp0.global_dof_count)
    cache = metal_cache(s)
    first_run = metal_system(s, cache, q, K; reciprocal_tiles=true)
    tables = Core_._metal_reciprocal_tables[cache.gather_tables]
    kept = tables.scratch
    @test kept !== nothing
    # Another wavenumber in between must leave nothing behind in the scratch.
    metal_system(s, cache, q, 2K; reciprocal_tiles=true)
    again = metal_system(s, cache, q, K; reciprocal_tiles=true)
    @test tables.scratch === kept
    @test again.matrix == first_run.matrix && again.rhs == first_run.rhs
    runs = fetch.([Threads.@spawn(metal_system(s, cache, q, K * i; reciprocal_tiles=true)) for i in (1, 2, 1, 2)])
    @test runs[1].matrix == runs[3].matrix == first_run.matrix
    @test runs[2].matrix == runs[4].matrix != first_run.matrix
    release_metal_regular_assembly_cache!(cache)
    @test !haskey(Core_._metal_reciprocal_tables, cache.gather_tables)
end

@testset "concurrent assemblies with large panels agree with single ones" begin
    s = large_panel_setup(:xy)
    q = full_drives(s.dp0.global_dof_count)
    cache = metal_cache(s)
    wavenumbers = collect(large_panel_wavenumbers(s))
    assembled(k) = metal_system(s, cache, q, k; large_panels=large_panel_plan(LargePanelRules(s.mesh, 4), k),
        gpu_touching_panels=true, reciprocal_tiles=true)
    alone = assembled.(wavenumbers)
    @test alone[1].matrix != alone[2].matrix
    order = [1, 2, 1, 2]
    for (i, run) in zip(order, fetch.([Threads.@spawn(assembled(wavenumbers[i])) for i in order]))
        @test run.matrix == alone[i].matrix && run.rhs == alone[i].rhs
    end
    release_metal_regular_assembly_cache!(cache)
end

@testset "a failure after the tiles were launched leaves the cache usable: large panels $panels" for panels in (false, true)
    s = panels ? large_panel_setup(:xy) : setup(:xy)
    q = full_drives(s.dp0.global_dof_count)
    cache = metal_cache(s)
    k = panels ? last(large_panel_wavenumbers(s)) : K
    large_panels = panels ? large_panel_plan(LargePanelRules(s.mesh, 4), k) : nothing
    tiles(; kwargs...) = metal_system(s, cache, q, k; large_panels, gpu_touching_panels=panels, reciprocal_tiles=true, kwargs...)
    expected = tiles()
    for _ in 1:3
        # No singular kernel takes this cache, and the singular pass runs after the tiles.
        @test_throws Exception tiles(; device_singular_cache=:broken)
    end
    withenv(TILES => "32") do
        # Without the last tile's node range the loop over the tiles fails half-way, with work in flight.
        queue = Metal.global_queue(Metal.device())
        tables = Core_._metal_reciprocal_tables_for(cache, 32)
        nodes = tables.gather.chunk_node_offsets
        last_offset = pop!(nodes)
        Metal.synchronize()
        @test_throws BoundsError tiles()
        # An open or unfinished command buffer here means that buffers were freed under running work.
        @test queue.cmdbuf === nothing && isempty(queue.roots) && isempty(queue.cleanups)
        push!(nodes, last_offset)
    end
    after = tiles()
    @test after.matrix == expected.matrix && after.rhs == expected.rhs
    release_metal_regular_assembly_cache!(cache)
end

@testset "a failed frequency frees its large-panel tables after the GPU has finished with them" begin
    s = large_panel_setup(:xy)
    q, k = full_drives(s.dp0.global_dof_count), last(large_panel_wavenumbers(s))
    large_panels = large_panel_plan(LargePanelRules(s.mesh, 4), k)
    cache = metal_cache(s)
    # Records, at each release of the tables, whether the queue was empty, and then releases them.
    idle, before = Bool[], Base.get_world_counter()
    @eval Core_ function _release_metal_large_panel_tables!(tables::MetalLargePanelTables)
        queue = Metal.global_queue(Metal.device())
        push!($idle, queue.cmdbuf === nothing && isempty(queue.cleanups))
        return Base.invoke_in_world($before, _release_metal_large_panel_tables!, tables)
    end
    run(; kwargs...) = Base.invokelatest(metal_system, s, cache, q, k; large_panels, gpu_touching_panels=true, kwargs...)
    for (reciprocal_tiles, node_offsets) in (
        (true, () -> Core_._metal_reciprocal_tables_for(cache, 32).gather.chunk_node_offsets),
        (false, () -> Core_._metal_fused_gather_tables(cache).chunk_node_offsets),
    )
        # The stock kernels need a second chunk to have work in flight when they fail.
        withenv(TILES => "32", "BLAB_METAL_GATHER_BUDGET_MB" => reciprocal_tiles ? nothing : "1") do
            empty!(idle)
            expected = run(; reciprocal_tiles)
            @test idle == [true]
            nodes = node_offsets()
            last_offset = pop!(nodes)
            @test_throws BoundsError run(; reciprocal_tiles)
            @test idle == [true, true]
            push!(nodes, last_offset)
            @test run(; reciprocal_tiles).matrix == expected.matrix
        end
    end
    release_metal_regular_assembly_cache!(cache)
end

@testset "right-hand sides count in the memory budget" begin
    size(nodes, drives; budget=512e6) = Core_._metal_reciprocal_budget_tile(budget, nodes, drives)
    bytes(tile, nodes, drives) = 192.0 * tile^2 + 8.0 * nodes * drives * tile
    # One or two drives on ordinary meshes keep the full tile.
    @test all(size(nodes, drives) >= 512 for nodes in (500, 5_000, 20_000), drives in (1, 2))
    for (nodes, drives) in ((20_000, 12), (50_000, 8), (5_000, 100))
        tile = size(nodes, drives)
        @test 32 < tile < 512
        @test bytes(tile, nodes, drives) <= 512e6 < bytes(tile + 1, nodes, drives)
    end
    @test size(1_000_000, 50) == 32
    @test size(10, 1; budget=1e5) < 32
end

@testset "tile setting" begin
    @test Core_.metal_reciprocal_tile_setting("") == Core_.metal_reciprocal_tile_setting("AUTO") == 512
    @test Core_.metal_reciprocal_tile_setting("off") == 0
    @test Core_.metal_reciprocal_tile_setting("64") == 64
    for value in ("0", "16", "1024", "yes")
        @test_throws ErrorException Core_.metal_reciprocal_tile_setting(value)
    end
end
