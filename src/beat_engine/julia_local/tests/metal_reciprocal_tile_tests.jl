# Run on Metal hardware under julia_metal (scripts/qualify_accelerator.py); unavailable hardware
# must not certify this gate. Reciprocal tiles against the stock kernels and CPU Float64, for the
# assembled system itself.
using Test, StaticArrays, LinearAlgebra
import Metal
include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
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

function setup(mode; order=4, T=Float32)
    mesh = fixture(T, mode)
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
    for (order, panels) in ((1, false), (2, false), (4, true))
        s = setup(:off; order)
        q, k = sparse_drives(s.dp0.global_dof_count), panels ? 40K : K
        plan = panels ? large_panel_plan(LargePanelRules(s.mesh, 4), k) : nothing
        @test panels == (plan !== nothing)
        cache = metal_cache(s)
        stock = metal_system(s, cache, q, k; large_panels=plan)
        asked = metal_system(s, cache, q, k; large_panels=plan, reciprocal_tiles=true)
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

@testset "a failure after the tiles were launched leaves the cache usable" begin
    s = setup(:xy)
    q = full_drives(s.dp0.global_dof_count)
    cache = metal_cache(s)
    expected = metal_system(s, cache, q, K; reciprocal_tiles=true)
    for _ in 1:3
        # No singular kernel takes this cache, and the singular pass runs after the tiles.
        @test_throws Exception metal_system(s, cache, q, K; reciprocal_tiles=true, device_singular_cache=:broken)
    end
    withenv(TILES => "32") do
        # Without the last tile's node range the loop over the tiles fails half-way, with work in flight.
        queue = Metal.global_queue(Metal.device())
        tables = Core_._metal_reciprocal_tables_for(cache, 32)
        nodes = tables.gather.chunk_node_offsets
        last_offset = pop!(nodes)
        Metal.synchronize()
        @test_throws BoundsError metal_system(s, cache, q, K; reciprocal_tiles=true)
        # An open or unfinished command buffer here means that buffers were freed under running work.
        @test queue.cmdbuf === nothing && isempty(queue.roots) && isempty(queue.cleanups)
        push!(nodes, last_offset)
    end
    after = metal_system(s, cache, q, K; reciprocal_tiles=true)
    @test after.matrix == expected.matrix && after.rhs == expected.rhs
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
