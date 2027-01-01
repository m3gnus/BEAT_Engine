# Run explicitly on Metal hardware; unavailable hardware must not certify this gate.
# The static near correction on Metal's three routes (the four operators, the
# fused exterior Burton-Miller system and the combined coupled A and C) agrees
# with the CPU routes, which near_correction_routes_tests.jl checks against an
# independent reference; a zero-pair plan is bit-identical; the modes that do
# not read the exclusion bitmap refuse.
using Test, StaticArrays, LinearAlgebra, Metal
if !isdefined(@__MODULE__, :BeatEngineCore)
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
end
using .BeatEngineCore
const B = BeatEngineCore
const V3 = SVector{3,Float64}

include(joinpath(@__DIR__, "near_correction_static_helpers.jl"))

relative(a, b) = norm(a .- b) / max(norm(b), floatmin(Float64))
float32_mesh(mesh) = BoundaryMesh([SVector{3,Float32}(v) for v in mesh.vertices], mesh.faces, mesh.physical_tags)
case_mesh(mode) = float32_mesh(mode == :off ? slab_mesh() :
    mode == :x ? slab_mesh(n=3, open_x0=true) :
    mode == :xy ? slab_mesh(n=3, open_x0=true, open_y0=true) :
    slab_mesh(n=3, origin=V3(0.05, 0.002, 0.05)))
host(o) = map(Array, (o.single_layer, o.double_layer, o.adjoint_double_layer, o.hypersingular))

"""Metal's three routes for one plan (or none): four operators, fused system, combined A and C."""
function metal_routes(mesh, p1, dp0, k, rule, mode, plan, singular, identity, q; large_panels=nothing)
    cache = B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule; singular_order=4, symmetry_mode=mode, near_static=plan)
    device_singular = B.build_metal_singular_correction_cache(singular)
    try
        operators = B.metal_host_operators(assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule;
            backend=:metal, skip_singular=false, singular_order=4, device_cache=cache, singular_cache=singular,
            device_singular_cache=device_singular, symmetry_mode=mode, large_panels=large_panels))
        four = host(operators)
        B.release_operator_storage!(operators)
        system = B.assemble_burton_miller_neumann_system_metal(mesh, p1, dp0, q, k, rule; device_cache=cache,
            singular_cache=singular, device_singular_cache=device_singular, identity_p1_p1=identity[1],
            identity_p1_dp0=identity[2], singular_order=4, symmetry_mode=mode, large_panels=large_panels)
        fused = (Array(system.matrix), Array(system.rhs))
        B.release_metal_burton_miller_system!(system)
        combined = nothing
        prepared = (device_cache=cache, device_singular_cache=device_singular, singular_cache=singular,
            symmetry_mode=mode, identity_p1_p1=identity[1], identity_p1_dp0=identity[2], p1=p1, dp0=dp0)
        # Ground has no combined kernels: the coupled route takes the four operators above
        # (metal_compiled_near_correction_tests.jl checks that fallback end to end).
        mode == :ground && @test B.metal_coupled_combined_support_reason(prepared, eltype(eltype(mesh.vertices))) ==
            "unsupported coupled symmetry mode"
        # The combined coupled assembly takes no large-panel plan (the BEM half of a coupled solve).
        if large_panels === nothing && mode in (:off, :x, :xy)
            result = B.assemble_coupled_burton_miller_metal(mesh, prepared, k)
            combined = (Array(result.a), Array(result.c))
            B.release_metal_coupled_burton_miller!(result)
        end
        return (four=four, fused=fused, combined=combined)
    finally
        B.release_metal_singular_correction_cache!(device_singular)
        B.release_metal_regular_assembly_cache!(cache)
    end
end

@test Metal.functional()

@testset "Metal static near correction: every route agrees with the CPU" begin
    T = Float32
    for storage in ("shared", "private"), mode in (:off, :x, :xy, :ground)
        withenv("BLAB_METAL_OPERATOR_STORAGE" => storage) do
            mesh = case_mesh(mode)
            p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
            rule = triangle_rule(T, 2)
            k = T(2pi * 900 / 343)
            plan = build_near_correction_static_plan(mesh, mode; k_max=Float64(k))
            singular = near_correction_static_filter_singular_cache(build_singular_correction_cache(mesh, 4), plan)
            identity = (assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                        assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
            q = ComplexF32.(hcat([sin(i) for i in 1:dp0.global_dof_count], [cos(2i) for i in 1:dp0.global_dof_count]))
            cpu_cache = B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=4, symmetry_mode=mode, near_static=plan)
            cpu = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, singular_cache=singular, cpu_cache=cpu_cache, symmetry_mode=mode)
            plain = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, symmetry_mode=mode)
            lhs, rhs_operator = B.burton_miller_neumann_matrices(cpu, identity[1], identity[2], k)
            metal = metal_routes(mesh, p1, dp0, k, rule, mode, plan, singular, identity, q)
            # The correction is far above Float32 round-off on this slab.
            @test relative(cpu.hypersingular, plain.hypersingular) > 1e-3
            for (a, b) in zip(metal.four, (cpu.single_layer, cpu.double_layer, cpu.adjoint_double_layer, cpu.hypersingular))
                @test relative(a, b) < 2e-5
            end
            @test relative(metal.fused[1], lhs) < 2e-5
            @test relative(metal.fused[2], rhs_operator * q) < 2e-5
            if metal.combined !== nothing
                @test relative(metal.combined[1], lhs) < 2e-5
                @test relative(metal.combined[2], -rhs_operator) < 2e-5
            end
        end
    end
end

@testset "Metal static near correction with large panels agrees with the CPU" begin
    # near_correction_routes_tests.jl checks the CPU against an independent reference.
    T = Float32
    for storage in ("shared", "private"), mode in (:off, :x, :xy, :ground)
        withenv("BLAB_METAL_OPERATOR_STORAGE" => storage) do
            mesh = float32_mesh(large_panel_pairs_mesh(plane=mode == :ground ? 2 : 1))
            p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
            rule = triangle_rule(T, 2)
            k = T(8 / 0.05)
            panels = large_panel_plan(LargePanelRules(mesh, 4), k)
            @test panels !== nothing
            plan = build_near_correction_static_plan(mesh, mode; k_max=Float64(k))
            @test any(pair -> B._large_panel_pair_is_large(panels, pair), plan.moments.selection.pairs)
            singular = near_correction_static_filter_singular_cache(build_singular_correction_cache(mesh, 4), plan)
            identity = (assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                        assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
            q = ComplexF32.(hcat([sin(i) for i in 1:dp0.global_dof_count], [cos(2i) for i in 1:dp0.global_dof_count]))
            cpu_cache = B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=4, symmetry_mode=mode, near_static=plan)
            cpu = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, singular_cache=singular, cpu_cache=cpu_cache, symmetry_mode=mode, large_panels=panels)
            near_only = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, singular_cache=singular, cpu_cache=cpu_cache, symmetry_mode=mode)
            unfiltered = build_singular_correction_cache(mesh, 4)
            none = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, singular_cache=unfiltered, symmetry_mode=mode)
            panels_only = assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
                singular_order=4, singular_cache=unfiltered, symmetry_mode=mode, large_panels=panels)
            # Counting P in both corrections would miss far beyond the Metal tolerance (the fused
            # route's large-panel kernel holds this exclusion on Metal; the host holds it elsewhere).
            @test relative(near_only.hypersingular .+ (panels_only.hypersingular .- none.hypersingular), cpu.hypersingular) > 0.1
            lhs, rhs_operator = B.burton_miller_neumann_matrices(cpu, identity[1], identity[2], k)
            metal = metal_routes(mesh, p1, dp0, k, rule, mode, plan, singular, identity, q; large_panels=panels)
            # The panel rules are far above Float32 round-off here.
            @test relative(cpu.hypersingular, near_only.hypersingular) > 1e-3
            for (a, b) in zip(metal.four, (cpu.single_layer, cpu.double_layer, cpu.adjoint_double_layer, cpu.hypersingular))
                @test relative(a, b) < 2e-5
            end
            @test relative(metal.fused[1], lhs) < 2e-5
            @test relative(metal.fused[2], rhs_operator * q) < 2e-5
        end
    end
end

@testset "Metal static near correction: a zero-pair plan is bit-identical (Q8)" begin
    T = Float32
    for mode in (:off, :xy)
        mesh = case_mesh(mode)
        p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
        rule = triangle_rule(T, 2)
        k = T(2pi * 700 / 343)
        plan = build_near_correction_static_plan(mesh, mode; k_max=Float64(k), separation=1e-9, singular_closeness=1e-9)
        @test isempty(plan.moments.selection.pairs)
        singular = build_singular_correction_cache(mesh, 4)
        identity = (assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                    assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
        q = ones(ComplexF32, dp0.global_dof_count, 1)
        off = metal_routes(mesh, p1, dp0, k, rule, mode, nothing, singular, identity, q)
        on = metal_routes(mesh, p1, dp0, k, rule, mode, plan, singular, identity, q)
        @test all(a == b for (a, b) in zip(on.four, off.four))
        @test on.fused == off.fused
        @test on.combined == off.combined
    end
end

@testset "Metal static near correction: both phasor conventions" begin
    T = Float32
    mesh = case_mesh(:x)
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    rule = triangle_rule(T, 2)
    k = T(2pi * 1200 / 343)
    plan = build_near_correction_static_plan(mesh, :x; k_max=Float64(k))
    singular = near_correction_static_filter_singular_cache(build_singular_correction_cache(mesh, 4), plan)
    identity = (assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:x),
                assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:x))
    q = ones(ComplexF32, dp0.global_dof_count, 1)
    negative = with_phasor_convention(() -> metal_routes(mesh, p1, dp0, k, rule, :x, plan, singular, identity, q), NEGATIVE_TIME_PHASOR)
    positive = with_phasor_convention(() -> metal_routes(mesh, p1, dp0, k, rule, :x, plan, singular, identity, q), POSITIVE_TIME_PHASOR)
    for (a, b) in zip(positive.four, negative.four)
        @test relative(a, conj.(b)) < 1e-6
    end
    @test relative(positive.fused[1], conj.(negative.fused[1])) < 1e-6
    @test relative(positive.combined[2], conj.(negative.combined[2])) < 1e-6
end

@testset "Metal static near correction: modes without the bitmap refuse" begin
    T = Float32
    mesh = case_mesh(:off)
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    rule = triangle_rule(T, 2)
    k = T(2pi * 500 / 343)
    plan = build_near_correction_static_plan(mesh, :off; k_max=Float64(k))
    message(f) = try
        f(); ""
    catch error
        sprint(showerror, error)
    end
    @test B.near_correction_static_backend_refusal(:metal) === nothing
    for (key, value, text) in (("BLAB_METAL_REGULAR_KERNEL_MODE", "pair_atomic", "pair_gather"),
                               ("BLAB_METAL_SINGULAR_MODE", "host", "native singular"),
                               ("BLAB_METAL_ASSEMBLY_MODE", "host_staged", "host-staged"))
        withenv(key => value) do
            refusal = B.near_correction_static_backend_refusal(:metal)
            @test refusal !== nothing && occursin(text, refusal) && occursin("turn the near correction off", refusal)
        end
    end
    withenv("BLAB_METAL_REGULAR_KERNEL_MODE" => "pair_atomic") do
        cache = B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule; singular_order=4, near_static=plan)
        try
            @test occursin("pair_gather", message(() -> assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule;
                backend=:metal, skip_singular=false, singular_order=4, device_cache=cache)))
        finally
            B.release_metal_regular_assembly_cache!(cache)
        end
    end
    withenv("BLAB_METAL_ASSEMBLY_MODE" => "host_staged") do
        @test occursin("host-staged", message(() -> B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule;
            singular_order=4, near_static=plan)))
    end
    # Both Metal routes refuse a device singular cache without the host cache it came from.
    planned = B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule; singular_order=4, near_static=plan)
    device_singular = B.build_metal_singular_correction_cache(
        near_correction_static_filter_singular_cache(build_singular_correction_cache(mesh, 4), plan))
    try
        @test occursin("pass the host singular cache", message(() -> assemble_regular_galerkin_operators(
            mesh, p1, dp0, k, rule; backend=:metal, skip_singular=false, singular_order=4, device_cache=planned,
            device_singular_cache=device_singular)))
        identity = (assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1),
                    assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0))
        @test occursin("pass the host singular cache", message(() -> B.assemble_burton_miller_neumann_system_metal(
            mesh, p1, dp0, ones(ComplexF32, dp0.global_dof_count, 1), k, rule; device_cache=planned,
            device_singular_cache=device_singular, identity_p1_p1=identity[1], identity_p1_dp0=identity[2],
            singular_order=4)))
    finally
        B.release_metal_singular_correction_cache!(device_singular)
        B.release_metal_regular_assembly_cache!(planned)
    end
    # A Metal cache built without the plan cannot take one.
    bare = B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule; singular_order=4)
    try
        @test occursin("different static near correction", message(() -> assemble_regular_galerkin_operators(
            mesh, p1, dp0, k, rule; backend=:metal, skip_singular=false, singular_order=4, device_cache=bare,
            near_static=plan)))
        # An unfiltered host singular cache is refused: the device cache built from it would add P twice.
        planned = B.build_metal_regular_assembly_cache(mesh, p1, dp0, rule; singular_order=4, near_static=plan)
        try
            @test occursin("still integrates pairs", message(() -> assemble_regular_galerkin_operators(
                mesh, p1, dp0, k, rule; backend=:metal, skip_singular=false, singular_order=4, device_cache=planned,
                singular_cache=build_singular_correction_cache(mesh, 4))))
        finally
            B.release_metal_regular_assembly_cache!(planned)
        end
    finally
        B.release_metal_regular_assembly_cache!(bare)
    end
end
