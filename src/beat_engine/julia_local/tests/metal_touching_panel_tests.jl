# Run on Metal hardware under julia_metal (scripts/qualify_accelerator.py); unavailable hardware
# must not certify this gate. The large panels' touching pairs on the GPU against CPU Float64,
# pair by pair and in the assembled system.
using Test, StaticArrays, LinearAlgebra
import Metal
include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "large_panel_test_helpers.jl"))
const C = BeatEngineCore

@test Metal.functional()

relative(a, b) = norm(a - b) / norm(b)
const MODES = (:off, :x, :xy, :ground, :x_ground)
ENV["BLAB_BEAT_LARGE_PANEL_KH"] = "6"

function setup(mode, ::Type{T}) where {T}
    # On the ground, not above it: only then do panels touch their ground images.
    mesh = _large_panel_sphere(T; symmetry=mode === :ground ? :standing : mode)
    p1, dp0, rule = build_p1_space(mesh), build_dp0_space(mesh), triangle_rule(T, 4)
    return (; mesh, p1, dp0, rule, mode, singular=build_singular_correction_cache(mesh, 4),
        ipp=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
        ipq=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
end
metal_cache(s) = build_metal_regular_assembly_cache(s.mesh, s.p1, s.dp0, s.rule; singular_order=4, symmetry_mode=s.mode)
plan_of(s, k) = large_panel_plan(LargePanelRules(s.mesh, 4), k)
# Drives on all panels, on a few, and on none.
drives(count) = ComplexF32[j == 1 ? complex(sin(0.7f0i), cos(0.4f0i)) : j == 2 && i <= 5 ? 1f0 - 2f0im : 0 for i in 1:count, j in 1:3]

function metal_system(s, cache, k; q=drives(s.dp0.global_dof_count), plan=plan_of(s, k), kwargs...)
    system = assemble_burton_miller_neumann_system_metal(s.mesh, s.p1, s.dp0, q, k, s.rule; device_cache=cache,
        singular_cache=s.singular, identity_p1_p1=s.ipp, identity_p1_dp0=s.ipq, singular_order=4, symmetry_mode=s.mode,
        large_panels=plan, kwargs...)
    host = C.metal_host_burton_miller_system(system)
    result = (matrix=copy(host.matrix), rhs=copy(host.rhs), touching=system.touching_panels, pairs=system.regular_pairs)
    release_metal_burton_miller_system!(system)
    return result
end

# The mixed wavenumber of the large-panel gates, and one that needs the highest Duffy order (16).
mixed(s) = Float32(_large_panel_mixed_k(s.mesh))
highest(s) = Float32(28 / maximum(LargePanelRules(s.mesh).max_edges))

@testset "each kind of touching pair: $mode" for mode in MODES
    s, double = setup(mode, Float32), setup(mode, Float64)
    cache = metal_cache(s)
    direct = C.build_metal_singular_correction_cache(s.singular)
    pipeline = C._metal_duffy_pipeline_for(Metal.device())
    @test pipeline !== nothing
    passes = [(C.SymmetryTransform(:identity, SVector{3,Int}(1, 1, 1), 1), direct); collect(zip(cache.image_transforms, cache.image_singular_caches))]
    for (transform, images) in zip(cache.image_transforms, cache.image_singular_caches)
        @test images.pair_count > 0
    end
    # One pair's blocks on the CPU: in Float32 with the vectorized method of the CPU pass, in Float64
    # with the plain one.
    function cpu_blocks(mesh::BoundaryMesh{T}, a, b, transform, info, order, k) where {T}
        duffy = C.remapped_duffy_rule(C.duffy_rule(T, order, info.kind), info.kind, C.singular_orientation_key(info)[2:5]...)
        T === Float32 && (duffy = only(C._beat_cpu_duffy_rule_soas([duffy])))
        na, nb = mesh.normals[a], C.reflect_normal(transform, mesh.normals[b])
        curls(face) = C.surface_curls(mesh.face_vertices[face], mesh.normals[face])
        return C._beat_cpu_bm_pair_blocks(mesh.face_vertices[a], C.reflect_vertices(transform, mesh.face_vertices[b]), na, nb,
            curls(a), map(c -> SVector{3,T}(transform.determinant .* transform.signs .* c), curls(b)), dot(na, nb),
            4 * mesh.areas[a] * mesh.areas[b], T(k), C.burton_miller_coupling(T(k)), duffy.test_points, duffy.trial_points, duffy.weights)
    end
    for k in (mixed(s), highest(s))
        over_passes = NTuple{2,Float64}[]
        for (transform, singular) in passes
            plan, parts, n = plan_of(s, k), 4, singular.pair_count
            # The launch must overwrite what the stock pass left.
            lhs, rhs = Metal.fill(7f0 + 0im, n * parts, 9), Metal.fill(7f0 + 0im, n * parts, 3)
            signs = Float32.((transform.signs..., (transform.determinant .* transform.signs)...))
            C._launch_metal_duffy_pairs!(lhs, rhs, (; pipeline, plan, mesh=s.mesh, transform), cache, singular, k, signs, parts)
            Metal.synchronize()
            L, R = Array(lhs), Array(rhs)
            kinds = Set{Int}()
            worst = worst_cpu = 0.0
            for (i, pair) in enumerate(C._metal_touching_pairs_for(s.mesh, singular, transform))
                a, b = Int(pair.test_index), Int(pair.trial_index)
                if !C._large_panel_pair_is_large(plan, pair)
                    @test all(==(7), L[i, :]) && all(==(7), R[i, :])
                    continue
                end
                va, vb = double.mesh.face_vertices[a], C.reflect_vertices(transform, double.mesh.face_vertices[b])
                info = transform.label === :identity ? C.adjacency_info(double.mesh.faces[a], double.mesh.faces[b]) :
                    C.geometric_adjacency_info(va, vb; tolerance=1e-6)
                order = C._large_panel_pair_order(plan, pair)
                expected = cpu_blocks(double.mesh, a, b, transform, info, order, k)
                single = cpu_blocks(s.mesh, a, b, transform, info, order, k)
                worst = max(worst, relative(reshape(L[i, :], 3, 3), expected[1]), relative(R[i, :], expected[2]))
                worst_cpu = max(worst_cpu, relative.(single, expected)...)
                @test all(iszero, L[(i + n):n:end, :]) && all(iszero, R[(i + n):n:end, :])
                push!(kinds, pair.kind)
            end
            @info "touching pairs against Float64" mode k transform.label sort!(collect(kinds)) worst worst_cpu
            # An image pass may have no large panel among its pairs. Float32 rounding is the only
            # difference from Float64: the largest measured is 2.3e-5, at order 16, so 5e-5 leaves a factor 2.
            @test isempty(kinds) ? transform.label === :xy : worst < 5e-5
            push!(over_passes, (worst, worst_cpu))
            transform.label === :identity && @test kinds == Set((1, 2, 3))
            k == highest(s) && transform.label === :identity && @test maximum(plan.singular_orders) == 16
            transform.label in (:x, :y, :rigid_ground) && @test kinds ⊇ Set((2, 3))
        end
        # Taken over the passes at one frequency; a pass of a few pairs can go either way.
        @test maximum(first, over_passes) < maximum(last, over_passes)
    end
    C.release_metal_singular_correction_cache!(direct)
    @test !haskey(C._metal_touching_pairs, direct.gather_tables)
    release_metal_regular_assembly_cache!(cache)
end

@testset "assembled system: $mode" for mode in MODES
    s, double = setup(mode, Float32), setup(mode, Float64)
    cache = metal_cache(s)
    for k in (mixed(s), highest(s)), storage in ("shared", "private")
        withenv("BLAB_METAL_OPERATOR_STORAGE" => storage) do
            q = drives(s.dp0.global_dof_count)
            cpu(plan) = assemble_burton_miller_neumann_system_cpu(double.mesh, double.p1, double.dp0, ComplexF64.(q), Float64(k), double.rule;
                identity_p1_p1=double.ipp, identity_p1_dp0=double.ipq, singular_order=4, singular_cache=double.singular,
                symmetry_mode=mode, large_panels=plan)
            reference = cpu(plan_of(double, Float64(k)))
            stock = metal_system(s, cache, k)
            gpu = metal_system(s, cache, k; gpu_touching_panels=true)
            host = withenv(() -> metal_system(s, cache, k; gpu_touching_panels=true), C.BEAT_METAL_TOUCHING_ENV => "cpu")
            @test (stock.touching, gpu.touching, host.touching) === (:cpu, :gpu, :cpu)
            @test host.matrix == stock.matrix && host.rhs == stock.rhs
            @test gpu.pairs == stock.pairs
            @info "assembled system against Float64" mode k storage gpu=relative(gpu.matrix, reference.matrix) host=relative(stock.matrix, reference.matrix)
            @test relative(gpu.matrix, reference.matrix) < 1.1 * relative(stock.matrix, reference.matrix) + 1e-7
            for drive in 1:2
                @test relative(gpu.rhs[:, drive], reference.rhs[:, drive]) < 1.1 * relative(stock.rhs[:, drive], reference.rhs[:, drive]) + 1e-7
            end
            @test iszero(gpu.rhs[:, 3])
        end
    end
    release_metal_regular_assembly_cache!(cache)
end

@testset "what the GPU does not cover stays on the host" begin
    s = setup(:off, Float32)
    plan = plan_of(s, mixed(s))
    covered(args...) = C._metal_duffy_plan_pipeline(args...) !== nothing
    @test covered(plan, nothing, Float32)
    @test !covered(nothing, nothing, Float32)
    @test !covered(plan, nothing, Float64)
    @test !covered(plan, :near_static, Float32)
    @test !covered(large_panel_plan(LargePanelRules(s.mesh, 17), mixed(s)), nothing, Float32)
    withenv(C.BEAT_METAL_TOUCHING_ENV => "nonsense") do
        @test_throws ErrorException covered(plan, nothing, Float32)
    end
    cache = metal_cache(s)
    @test metal_system(s, cache, 1f0; plan=nothing, gpu_touching_panels=true).touching === :none
    release_metal_regular_assembly_cache!(cache)
end

@testset "a split pass gives the same blocks" begin
    s = setup(:xy, Float32)
    cache, k = metal_cache(s), highest(s)
    singular = C.build_metal_singular_correction_cache(s.singular)
    touching = (; pipeline=C._metal_duffy_pipeline_for(Metal.device()), plan=plan_of(s, k), mesh=s.mesh,
        transform=C.SymmetryTransform(:identity, SVector{3,Int}(1, 1, 1), 1))
    pairs = C._metal_touching_pairs_for(s.mesh, singular, touching.transform)
    function blocks(options...)
        lhs, rhs = Metal.fill(7f0 + 0im, 4singular.pair_count, 9), Metal.fill(7f0 + 0im, 4singular.pair_count, 3)
        C._launch_metal_duffy_pairs!(lhs, rhs, touching, cache, singular, k, (1f0, 1f0, 1f0, 1f0, 1f0, 1f0), 4, options...)
        Metal.synchronize()
        return Array(lhs), Array(rhs)
    end
    groups = length(unique(launch -> launch[1:2], C._metal_duffy_launches(touching.plan, pairs)))
    @test length(C._metal_duffy_launches(touching.plan, pairs)) == groups
    @test length(C._metal_duffy_launches(touching.plan, pairs, 1e6)) > 2groups
    @test blocks(1e6) == blocks()
    C.release_metal_singular_correction_cache!(singular)
    release_metal_regular_assembly_cache!(cache)
end

@testset "concurrent assemblies, and a failure with work in flight" begin
    s = setup(:xy, Float32)
    cache = metal_cache(s)
    run(k; kwargs...) = metal_system(s, cache, k; gpu_touching_panels=true, kwargs...)
    first_run, second = run(mixed(s)), run(highest(s))
    runs = fetch.([Threads.@spawn(run(k)) for k in (mixed(s), highest(s), mixed(s), highest(s))])
    @test runs[1].matrix == runs[3].matrix == first_run.matrix
    @test runs[2].matrix == runs[4].matrix == second.matrix
    # With part of the right-hand side's gather map freed, the pass fails right after it launched
    # the touching pairs and the matrix gather, before its own synchronization.
    queue = Metal.global_queue(Metal.device())
    singular = C.build_metal_singular_correction_cache(s.singular)
    tables = C._metal_singular_gather_tables(cache, singular, C._metal_singular_part_count())
    Metal.unsafe_free!(tables.rhs.entry_indices)
    Metal.synchronize()
    @test_throws "freed reference" run(mixed(s); device_singular_cache=singular)
    @test haskey(C._metal_touching_pairs, singular.gather_tables)   # the touching pairs were launched
    @test queue.cmdbuf === nothing && isempty(queue.roots) && isempty(queue.cleanups)
    @test run(mixed(s)).matrix == first_run.matrix
    C.release_metal_singular_correction_cache!(singular)
    release_metal_regular_assembly_cache!(cache)
end
