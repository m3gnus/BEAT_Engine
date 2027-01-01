# Run standalone or from runtests.jl. The static near correction on the CPU
# assembly routes: every route excludes the pairs of P and adds their moment
# blocks before the row weights (G-routes), a zero-pair plan changes nothing
# bit for bit (Q8), both phasor conventions conjugate, and the refusals name
# their remedy. Metal's routes are checked against these in
# metal_near_correction_routes_tests.jl.
if !isdefined(@__MODULE__, :BeatEngineCore)
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
end
isdefined(@__MODULE__, :BeatEngineCoupled) || include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupled.jl"))
isdefined(@__MODULE__, :BeatEngineCoupledCondensed) ||
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupledCondensed.jl"))

module NearCorrectionRoutesTests
using Test, LinearAlgebra, StaticArrays
using ..BeatEngineCore
using ..BeatEngineCoupledCondensed
const B = BeatEngineCore
const V3 = SVector{3,Float64}

include(joinpath(@__DIR__, "near_correction_static_helpers.jl"))

relative(a, b) = norm(a .- b) / max(norm(b), floatmin(Float64))
operator_tuple(o) = (o.single_layer, o.double_layer, o.adjoint_double_layer, o.hypersingular)
const KEYS = (:single_layer, :double_layer, :adjoint_double_layer, :hypersingular)

"""The slab of each symmetry mode: whole, a half (open on x = 0), a quarter, or lifted over the ground."""
case_mesh(mode) = mode == :off ? slab_mesh() :
    mode == :x ? slab_mesh(n=3, open_x0=true) :
    mode == :xy ? slab_mesh(n=3, open_x0=true, open_y0=true) :
    slab_mesh(n=3, origin=V3(0.05, 0.002, 0.05))

"""Assemble the four operators on a route: `:scalar`, `:simd` or `:condensed`."""
function route_operators(route, mesh, p1, dp0, k, rule, mode, singular_cache; plan=nothing, singular_order=4,
    large_panels=nothing)
    cache = B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=singular_order,
        symmetry_mode=mode, near_static=plan)
    route == :condensed && return assemble_condensed_regular_operators(mesh, p1, dp0, k, rule;
        skip_singular=false, singular_order=singular_order, singular_cache=singular_cache, cpu_cache=cache,
        symmetry_mode=mode)
    return B.assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=:cpu, skip_singular=false,
        singular_order=singular_order, singular_cache=singular_cache, cpu_cache=cache, symmetry_mode=mode,
        cpu_regular_kernel=route, large_panels=large_panels)
end

"""The fused Burton-Miller system on the CPU (`:scalar` or `:simd` regular and singular kernels)."""
function fused_system(kernel, mesh, p1, dp0, q, k, rule, mode, singular_cache, identity; plan=nothing, singular_order=4,
    large_panels=nothing)
    cache = B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=singular_order,
        symmetry_mode=mode, near_static=plan)
    return B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, k, rule;
        identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=singular_order,
        singular_cache=singular_cache, cpu_cache=cache, symmetry_mode=mode,
        regular_kernel=kernel, singular_kernel=kernel, large_panels=large_panels)
end

"""The reference: the unplanned operators with every pair of P taken out exactly as the
plain passes put it in (regular rule; Duffy for touching identity pairs; Duffy minus
regular on top of the regular rule for touching images), P's moment blocks put in, and
the row weights applied to that change.

With `large_panels`, `plain` carries the large-panel correction, so a pair of P comes out
with the rules that correction gave it: each panel's own rule on its side, and a touching
pair with a large panel at its raised Duffy order."""
function reference_operators(mesh, p1, dp0, k, rule, mode, plan, plain; singular_order=4, large_panels=nothing)
    T = Float64
    kk = B.outgoing_wavenumber(k)
    delta = (zeros(ComplexF64, size(plain.single_layer)), zeros(ComplexF64, size(plain.double_layer)),
             zeros(ComplexF64, size(plain.adjoint_double_layer)), zeros(ComplexF64, size(plain.hypersingular)))
    removed = (zeros(ComplexF64, size(plain.single_layer)), zeros(ComplexF64, size(plain.double_layer)),
               zeros(ComplexF64, size(plain.adjoint_double_layer)), zeros(ComplexF64, size(plain.hypersingular)))
    elements = B._beat_cpu_element_data(mesh, p1, dp0)
    base_quadrature = B._beat_cpu_regular_quadrature_data(mesh, rule)
    quadrature = large_panels === nothing ? base_quadrature :
        B._beat_cpu_panel_quadrature(mesh, large_panels, base_quadrature)
    transforms = collect(B.symmetry_transforms(mode; include_identity=true))
    order_of(pair) = large_panels === nothing || !B._large_panel_pair_is_large(large_panels, pair) ? singular_order :
        B._large_panel_pair_order(large_panels, pair)
    singular_by_order = Dict{Int,Any}()
    images_by_order = Dict{Int,Any}()
    for pair in plan.moments.selection.pairs
        order = order_of(pair)
        singular = get!(() -> B.build_singular_correction_cache(mesh, order), singular_by_order, order)
        images = get!(images_by_order, order) do
            [B._beat_cpu_image_singular_cache(mesh, order, eachindex(mesh.faces), t) for t in transforms[2:end]]
        end
        t = pair.transform
        trial_elements = t == 1 ? elements : B._beat_cpu_reflect_element_data(elements, transforms[t])
        trial_quadrature = t == 1 ? quadrature : B._beat_cpu_reflect_regular_quadrature_data(quadrature, transforms[t])
        test_data = elements[pair.test_index]
        trial_data = trial_elements[pair.trial_index]
        cache_pairs = t == 1 ? singular.pairs_by_test[pair.test_index] : images[t - 1].pairs_by_test[pair.test_index]
        hit = filter(p -> p.trial_index == pair.trial_index, cache_pairs)
        if t == 1 && !isempty(hit)
            B._beat_cpu_accumulate_singular_test!(removed..., elements, hit, singular.rules, kk)
        else
            t == 1 && @test pair.kind == B.NEAR_STATIC_KIND_REGULAR
            B._beat_cpu_accumulate_regular_pair!(removed..., test_data, trial_data, quadrature[pair.test_index],
                trial_quadrature[pair.trial_index], dot(test_data.normal, trial_data.normal),
                T(4) * test_data.area * trial_data.area, kk)
            if t > 1 && !isempty(hit)
                B._beat_cpu_accumulate_image_singular_delta_test!(removed..., elements, trial_elements, hit,
                    images[t - 1].rules, kk, quadrature, trial_quadrature)
            end
        end
    end
    B.near_correction_static_add_operators!(NamedTuple{KEYS}(delta), plan, p1, dp0, kk)
    weights = B.p1_symmetry_orbit_weights(mesh, mode)
    return NamedTuple{KEYS}(map((p, d, r) -> p .+ weights .* (d .- r), operator_tuple(plain), delta, removed))
end

@testset "static near correction: every CPU route excludes P and adds its blocks" begin
    k = 2pi * 900 / 343
    for mode in (:off, :x, :xy, :ground)
        mesh = case_mesh(mode)
        p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
        rule = B.triangle_rule(Float64, 2)
        plan = B.build_near_correction_static_plan(mesh, mode; k_max=k)
        counts = B.near_correction_static_counts(plan.moments.selection)
        @test counts["tier1_regular"] > 0 && counts["tier1_singular"] > 0
        mode in (:x, :xy, :ground) && @test counts["image"] > 0
        filtered = B.near_correction_static_filter_singular_cache(B.build_singular_correction_cache(mesh, 4), plan)
        plain = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, B.build_singular_correction_cache(mesh, 4))
        reference = reference_operators(mesh, p1, dp0, k, rule, mode, plan, plain)
        scalar = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, filtered; plan=plan)
        # The correction is large on a thin slab: these are not round-off changes.
        @test relative(scalar.hypersingular, plain.hypersingular) > 1e-3
        for (key, a, b) in zip(KEYS, operator_tuple(scalar), operator_tuple(reference))
            @test relative(a, b) < 1e-12
        end
        for route in (:simd, :condensed)
            other = route_operators(route, mesh, p1, dp0, k, rule, mode, filtered; plan=plan)
            for (a, b) in zip(operator_tuple(other), operator_tuple(scalar))
                @test relative(a, b) < 1e-12
            end
        end
        # The fused system equals the Burton-Miller combination of the corrected operators.
        identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                    B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
        q = ComplexF64.(hcat([sin(i) for i in 1:dp0.global_dof_count], [cos(2i) for i in 1:dp0.global_dof_count]))
        lhs, rhs_operator = B.burton_miller_neumann_matrices(scalar, identity[1], identity[2], k)
        for kernel in (:scalar, :simd)
            fused = fused_system(kernel, mesh, p1, dp0, q, k, rule, mode, filtered, identity; plan=plan)
            @test fused.near_static_pairs == length(plan.moments.selection.pairs)
            @test relative(fused.matrix, lhs) < 1e-12
            @test relative(fused.rhs, rhs_operator * q) < 1e-12
        end
        # The singular cache may also be left to the route; it filters it.
        unfiltered = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, B.build_singular_correction_cache(mesh, 4); plan=plan)
        @test all(a == b for (a, b) in zip(operator_tuple(unfiltered), operator_tuple(scalar)))
    end
end

@testset "static near correction with large panels: P is the correction's, every other pair gets the panel rules" begin
    for mode in (:off, :x, :xy, :ground)
        mesh = large_panel_pairs_mesh(plane=mode == :ground ? 2 : 1)
        p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
        rule = B.triangle_rule(Float64, 2)
        k = 8 / 0.05
        panels = B.large_panel_plan(B.LargePanelRules(mesh, 4), k)
        @test panels !== nothing
        @test 0 < count(!=(0), panels.panel_orders) < length(mesh.faces)
        plan = B.build_near_correction_static_plan(mesh, mode; k_max=k)
        large_pairs = count(pair -> B._large_panel_pair_is_large(panels, pair), plan.moments.selection.pairs)
        @test large_pairs > 0
        mode in (:x, :xy, :ground) &&
            @test any(pair -> pair.transform > 1 && B._large_panel_pair_is_large(panels, pair), plan.moments.selection.pairs)
        unfiltered = B.build_singular_correction_cache(mesh, 4)
        filtered = B.near_correction_static_filter_singular_cache(unfiltered, plan)
        none = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, unfiltered)
        panels_only = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, unfiltered; large_panels=panels)
        near_only = route_operators(:scalar, mesh, p1, dp0, k, rule, mode, filtered; plan=plan)
        reference = reference_operators(mesh, p1, dp0, k, rule, mode, plan, panels_only; large_panels=panels)
        # The test can tell: the panel rules move P's pairs, so counting them in both
        # corrections (about 160% here), or leaving the panel rules out, misses the reference.
        doubled = map((n, l, o) -> n .+ (l .- o), operator_tuple(near_only), operator_tuple(panels_only), operator_tuple(none))
        @test relative(doubled[4], reference.hypersingular) > 0.1
        @test relative(near_only.hypersingular, reference.hypersingular) > 1e-3
        for route in (:scalar, :simd)
            both = route_operators(route, mesh, p1, dp0, k, rule, mode, filtered; plan=plan, large_panels=panels)
            for (a, b) in zip(operator_tuple(both), operator_tuple(reference))
                @test relative(a, b) < 1e-12
            end
        end
        # The route filters the singular cache it is handed, for the panel rules' caches too.
        both = route_operators(:simd, mesh, p1, dp0, k, rule, mode, unfiltered; plan=plan, large_panels=panels)
        for (a, b) in zip(operator_tuple(both), operator_tuple(reference))
            @test relative(a, b) < 1e-12
        end
        identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                    B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
        q = ComplexF64.(hcat([sin(i) for i in 1:dp0.global_dof_count], [cos(2i) for i in 1:dp0.global_dof_count]))
        lhs, rhs_operator = B.burton_miller_neumann_matrices(reference, identity[1], identity[2], k)
        for kernel in (:scalar, :simd)
            fused = fused_system(kernel, mesh, p1, dp0, q, k, rule, mode, filtered, identity; plan=plan, large_panels=panels)
            @test relative(fused.matrix, lhs) < 1e-12
            @test relative(fused.rhs, rhs_operator * q) < 1e-12
        end
    end
end

"""The fused system with every pair of P taken out of `plain` by the scalar kernels, as
the plain passes put it in, and its moment blocks put in."""
function reference_fused(mesh, p1, dp0, q, k, rule, mode, plan, plain, coupling; singular_order=4)
    kk = B.outgoing_wavenumber(k)
    added = (zeros(ComplexF64, size(plain.matrix)), zeros(ComplexF64, size(plain.rhs)))
    removed = (zeros(ComplexF64, size(plain.matrix)), zeros(ComplexF64, size(plain.rhs)))
    elements = B._beat_cpu_element_data(mesh, p1, dp0)
    quadrature = B._beat_cpu_regular_quadrature_data(mesh, rule)
    singular = B.build_singular_correction_cache(mesh, singular_order)
    images = [(elements=B._beat_cpu_reflect_element_data(elements, t),
               quadrature=B._beat_cpu_reflect_regular_quadrature_data(quadrature, t),
               cache=B._beat_cpu_image_singular_cache(mesh, singular_order, eachindex(mesh.faces), t))
              for t in B.symmetry_image_transforms(mode)]
    for pair in plan.moments.selection.pairs
        direct = pair.transform == 1
        image = direct ? nothing : images[pair.transform - 1]
        trial = (direct ? elements : image.elements)[pair.trial_index]
        trial_quadrature = (direct ? quadrature : image.quadrature)[pair.trial_index]
        cache = direct ? singular : image.cache
        hit = filter(p -> p.trial_index == pair.trial_index, cache.pairs_by_test[pair.test_index])
        if direct && !isempty(hit)
            B._beat_cpu_bm_singular_test!(removed..., q, elements, hit, singular.rules, kk, coupling)
            continue
        end
        test = elements[pair.test_index]
        blocks = B._beat_cpu_bm_regular_pair_blocks(test, trial, quadrature[pair.test_index], trial_quadrature,
            dot(test.normal, trial.normal), 4 * test.area * trial.area, kk, coupling)
        B._beat_cpu_bm_scatter!(removed..., q, test.p1_dofs, trial.p1_dofs, trial.dp0_dof, blocks..., Val(false))
        direct || isempty(hit) || B._beat_cpu_bm_image_singular_delta_test!(removed..., q, elements, image.elements, hit,
            cache.rules, kk, quadrature, image.quadrature, coupling)
    end
    B.near_correction_static_add_burton_miller!(added..., q, plan, p1, dp0, kk, coupling)
    weights = B.p1_symmetry_orbit_weights(mesh, mode)
    return plain.matrix .+ weights .* (added[1] .- removed[1]), plain.rhs .+ weights .* (added[2] .- removed[2])
end

@testset "static near correction: every formulation, symmetry and wall" begin
    k = 2pi * 900 / 343
    shift = 0.02
    for mode in (:off, :x, :xy, :ground, :x_ground)
        mesh = mode == :x_ground ? slab_mesh(n=3, open_x0=true, origin=V3(0.0, 0.002, 0.05)) : case_mesh(mode)
        p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
        rule = B.triangle_rule(Float64, 2)
        plan = B.build_near_correction_static_plan(mesh, mode; k_max=k * hypot(1, shift))
        # Every reflection has pairs of its own, or the test would not see it double counted.
        @test all(t -> any(pair -> pair.transform == t, plan.moments.selection.pairs), 1:length(plan.excluded))
        identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                    B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
        q = ComplexF64.(hcat([sin(i) for i in 1:dp0.global_dof_count], [cos(2i) for i in 1:dp0.global_dof_count]))
        singular = B.build_singular_correction_cache(mesh, 4)
        walls = [i % 3 == 0 ? 2.0 - 1.0im : 0.0im for i in eachindex(mesh.faces)]
        for formulation in B.BEAT_CPU_FORMULATIONS, wall_ratio in (nothing, walls)
            system(kernel, near) = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, k, rule;
                identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, singular_cache=singular,
                symmetry_mode=mode, regular_kernel=kernel, singular_kernel=kernel, near_static=near,
                formulation, complex_k_shift=shift, wall_ratio)
            plain = system(:scalar, nothing)
            sources = wall_ratio === nothing ? q : B.BeatCpuPanelSources(q, dp0, wall_ratio, nothing)
            coupling = B._beat_cpu_formulation(formulation, B.outgoing_wavenumber(k), shift)
            matrix, rhs = reference_fused(mesh, p1, dp0, sources, k, rule, mode, plan, plain, coupling)
            @test relative(plain.matrix, matrix) > 1e-4
            for kernel in (:scalar, :simd)
                near = system(kernel, plan)
                @test near.near_static_pairs == length(plan.moments.selection.pairs)
                @test relative(near.matrix, matrix) < 1e-12
                @test relative(near.rhs, rhs) < 1e-12
            end
        end
    end
end

@testset "static near correction: the pressure equations' blocks match quadrature" begin
    mesh = case_mesh(:off)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    k = 2pi * 900 / 343
    # Far more damping than a solve uses, so that leaving it out would show.
    shift = 0.5
    plan = B.build_near_correction_static_plan(mesh, :off; k_max=1.001k * hypot(1, shift), separation=1.5)
    elements = B._beat_cpu_element_data(mesh, p1, dp0)
    quadrature = B._beat_cpu_element_quadrature(elements, B.collapsed_triangle_rule(Float64, 16, _ -> 16))
    checked = 0
    for (index, pair) in enumerate(plan.moments.selection.pairs)
        test, trial = elements[pair.test_index], elements[pair.trial_index]
        gap = norm(sum(test.vertices) - sum(trial.vertices)) / 3
        B.elements_are_adjacent(test.face, trial.face) && continue
        gap > 0.08 || continue
        checked += 1
        for (formulation, wavenumber) in ((:standard, k), (:complex_k, k * (1 + shift * im)))
            lhs, rhs = B._beat_cpu_bm_regular_pair_blocks(test, trial, quadrature[pair.test_index], quadrature[pair.trial_index],
                dot(test.normal, trial.normal), 4 * test.area * trial.area, k, B._beat_cpu_formulation(formulation, k, shift))
            block = B.near_correction_static_blocks(plan.moments, index, wavenumber)
            @test norm(block.single_layer + rhs) < 1e-7 * norm(rhs)
            # Coplanar pairs have no double layer.
            @test norm(block.double_layer + lhs) < 1e-7 * norm(lhs) + 1e-12 * norm(rhs)
        end
    end
    @test checked > 20
    # The same pairs as the fused system receives them: formulation, phasor sign and precision.
    for formulation in (:standard, :complex_k), T in (Float32, Float64), kk in (T(k), -T(k))
        coupling = B._beat_cpu_formulation(formulation, kk, shift)
        reference = B._beat_cpu_formulation(formulation, Float64(kk), shift)
        blocks = []
        B._near_static_foreach_bm_block(plan, p1, dp0, kk, coupling, Complex{T}) do _, _, _, lhs, rhs
            push!(blocks, (lhs, rhs))
        end
        @test length(blocks) == length(plan.moments.selection.pairs)
        worst = 0.0
        for (pair, (lhs, rhs)) in zip(plan.moments.selection.pairs, blocks)
            test, trial = elements[pair.test_index], elements[pair.trial_index]
            B.elements_are_adjacent(test.face, trial.face) && continue
            norm(sum(test.vertices) - sum(trial.vertices)) / 3 > 0.08 || continue
            a, b = B._beat_cpu_bm_regular_pair_blocks(test, trial, quadrature[pair.test_index], quadrature[pair.trial_index],
                dot(test.normal, trial.normal), 4 * test.area * trial.area, Float64(kk), reference)
            worst = max(worst, norm(rhs - b) / norm(b), norm(lhs - a) / (norm(a) + 1e-4 * norm(b)))
        end
        @test worst < (T === Float32 ? 1e-5 : 1e-7)
    end
end

@testset "static near correction beside far pairs and large panels" begin
    slab = slab_mesh(L=0.16, n=16, g=0.001, origin=V3(0.0, 0.0, -0.3))
    other = large_panel_pairs_mesh()
    offset = length(slab.vertices)
    faces = [slab.faces; [face .+ offset for face in other.faces]]
    mesh = BoundaryMesh([slab.vertices; other.vertices], faces, fill(1, length(faces)))
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 4)
    q = reshape(ComplexF64[sin(i) for i in 1:dp0.global_dof_count], :, 1)
    singular = B.build_singular_correction_cache(mesh, 4)
    identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:x),
                B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:x))
    k = 5 / 0.05
    plan = B.build_near_correction_static_plan(mesh, :x; k_max=k * 1.01)
    panels = B.large_panel_plan(B.LargePanelRules(mesh, 4), k)
    @test 0 < count(!=(0), panels.panel_orders) < length(mesh.faces)
    for formulation in B.BEAT_CPU_FORMULATIONS, large_panels in (nothing, panels)
        system(near, far_pairs, kernel=:simd) = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, k, rule;
            identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, singular_cache=singular,
            symmetry_mode=:x, regular_kernel=kernel, singular_kernel=kernel, near_static=near, far_pairs,
            formulation, large_panels)
        plain, plain_far = system(nothing, false), system(nothing, true)
        near, near_far = system(plan, false), system(plan, true)
        @test plain_far.matrix != plain.matrix
        # Distant pairs are never pairs of P, so the coarse rule moves both alike.
        @test relative(near_far.matrix .- near.matrix, plain_far.matrix .- plain.matrix) < 1e-6
        @test relative(near_far.matrix .- plain_far.matrix, near.matrix .- plain.matrix) < 1e-9
        @test relative(near_far.rhs .- plain_far.rhs, near.rhs .- plain.rhs) < 1e-9
        scalar = system(plan, false, :scalar)
        @test relative(near.matrix, scalar.matrix) < 1e-12
        @test relative(near.rhs, scalar.rhs) < 1e-12
    end
end

@testset "static near correction in a coupled system's pressure equation" begin
    mesh = case_mesh(:x)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 2)
    k, shift = 2pi * 900 / 343, 0.02
    plan = B.build_near_correction_static_plan(mesh, :x; k_max=k * hypot(1, shift))
    singular = B.near_correction_static_filter_singular_cache(B.build_singular_correction_cache(mesh, 4), plan)
    identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:x),
                B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:x))
    prepared = (; p1, dp0, rule, identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_cache=singular,
        cpu_assembly_cache=B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=4, symmetry_mode=:x, near_static=plan),
        symmetry_mode=:x)
    q = ComplexF64.(reshape([sin(i) for i in 1:dp0.global_dof_count], :, 1))
    for formulation in (:standard, :complex_k), kernel in (:scalar, :simd)
        coupled = B.assemble_coupled_pressure_equation_cpu(mesh, prepared, k, 4; formulation, complex_k_shift=shift, regular_kernel=kernel)
        exterior(near) = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, k, rule;
            identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, symmetry_mode=:x,
            regular_kernel=kernel, singular_kernel=kernel, near_static=near, formulation, complex_k_shift=shift)
        on, off = exterior(plan), exterior(nothing)
        @test relative(coupled.lhs, on.matrix) < 1e-13 && relative(coupled.rhs_operator * q, on.rhs) < 1e-12
        @test relative(coupled.lhs, off.matrix) > 1e-4
    end
end

@testset "static near correction under scattering loads" begin
    mesh = case_mesh(:off)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 2)
    k = 2pi * 900 / 343
    plan = B.build_near_correction_static_plan(mesh, :off; k_max=k)
    weights = [isodd(f) ? 0.26 - 0.81im : 0.0im for f in eachindex(mesh.faces)]
    loads = [cis(0.17 * f * j) for f in eachindex(mesh.faces), j in 1:2]
    identities = (identity_p1_p1=B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1),
                  identity_p1_dp0=B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0))
    for kernel in (:scalar, :simd)
        assembled(near; options...) = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, loads, k, rule;
            singular_order=4, regular_kernel=kernel, singular_kernel=kernel, near_static=near, options...)
        robin(near) = assembled(near; identity_p1_p1=nothing, identity_p1_dp0=nothing, robin_weights=weights)
        walls = assembled(plan; identities..., wall_ratio=3 .* weights)
        @test relative(robin(plan).matrix, walls.matrix) < 1e-12 && relative(robin(plan).rhs, walls.rhs) < 1e-12
        @test relative(robin(nothing).matrix, walls.matrix) > 1e-6
    end
end

@testset "static near correction inside a baffled cavity" begin
    slab = slab_mesh(n=3)
    # The cavity's normals point inwards; its top is the mouth.
    mesh = BoundaryMesh(slab.vertices, [(a, c, b) for (a, b, c) in slab.faces], slab.physical_tags)
    aperture = [i for i in eachindex(mesh.faces) if mesh.normals[i][3] < -0.9 && mesh.centroids[i][3] > 0.004]
    @test length(aperture) == 18
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 2)
    k = 2pi * 900 / 343
    plan = B.build_near_correction_static_plan(mesh, :off; k_max=k * 1.01)
    singular = B.build_singular_correction_cache(mesh, 4)
    identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1),
                B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0))
    q = zeros(ComplexF64, dp0.global_dof_count, 1)
    q[setdiff(1:length(mesh.faces), aperture)] .= 1
    for formulation in B.BEAT_CPU_FORMULATIONS
        system(kernel, near) = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, k, rule;
            identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, singular_cache=singular,
            regular_kernel=kernel, singular_kernel=kernel, near_static=near, formulation, aperture)
        scalar, simd, plain = system(:scalar, plan), system(:simd, plan), system(:simd, nothing)
        @test relative(simd.matrix, scalar.matrix) < 1e-12
        @test relative(simd.rhs, scalar.rhs) < 1e-12
        @test relative(simd.matrix, plain.matrix) > 1e-4
        # The aperture's columns, rebuilt by driving its panels one by one.
        columns = zeros(ComplexF64, dp0.global_dof_count, length(aperture))
        foreach(i -> columns[aperture[i], i] = 1, eachindex(aperture))
        open_system = B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, columns, k, rule;
            identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, singular_cache=singular,
            regular_kernel=:scalar, singular_kernel=:scalar, near_static=plan, formulation)
        @test relative(simd.matrix, open_system.matrix - open_system.rhs * simd.aperture_flux) < 1e-12
        # Both phasor conventions, with the correction and with large mouth panels.
        k_large = 10 / maximum(B.LargePanelRules(mesh, 4).max_edges)
        panels = B.large_panel_plan(B.LargePanelRules(mesh, 4), k_large)
        for (kk, near, large_panels) in ((k, plan, nothing), (k_large, nothing, panels))
            a, b = (B.with_phasor_convention(convention) do
                B.assemble_burton_miller_neumann_system_cpu(mesh, p1, dp0, q, kk, rule;
                    identity_p1_p1=identity[1], identity_p1_dp0=identity[2], singular_order=4, singular_cache=singular,
                    regular_kernel=:simd, singular_kernel=:simd, near_static=near, formulation, aperture, large_panels)
            end for convention in (B.NEGATIVE_TIME_PHASOR, B.POSITIVE_TIME_PHASOR))
            @test relative(a.matrix, conj.(b.matrix)) < 1e-12
            @test relative(a.rhs, conj.(b.rhs)) < 1e-12
            @test relative(a.aperture_flux, conj.(b.aperture_flux)) < 1e-12
        end
    end
end

@testset "static near correction: a zero-pair plan is bit-identical (Q8)" begin
    k = 2pi * 700 / 343
    for mode in (:off, :xy)
        mesh = case_mesh(mode)
        p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
        rule = B.triangle_rule(Float64, 2)
        plan = B.build_near_correction_static_plan(mesh, mode; k_max=k, separation=1e-9, singular_closeness=1e-9)
        @test isempty(plan.moments.selection.pairs)
        singular = B.build_singular_correction_cache(mesh, 4)
        for route in (:scalar, :simd, :condensed)
            off = route_operators(route, mesh, p1, dp0, k, rule, mode, singular)
            on = route_operators(route, mesh, p1, dp0, k, rule, mode, singular; plan=plan)
            @test all(a == b for (a, b) in zip(operator_tuple(on), operator_tuple(off)))
        end
        identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=mode),
                    B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=mode))
        q = ones(ComplexF64, dp0.global_dof_count, 1)
        for kernel in (:scalar, :simd)
            off = fused_system(kernel, mesh, p1, dp0, q, k, rule, mode, singular, identity)
            on = fused_system(kernel, mesh, p1, dp0, q, k, rule, mode, singular, identity; plan=plan)
            @test on.matrix == off.matrix && on.rhs == off.rhs
        end
    end
end

@testset "static near correction: both phasor conventions" begin
    mesh = case_mesh(:x)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 2)
    k = 2pi * 1200 / 343
    plan = B.build_near_correction_static_plan(mesh, :x; k_max=k)
    singular = B.near_correction_static_filter_singular_cache(B.build_singular_correction_cache(mesh, 4), plan)
    identity = (B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=:x),
                B.assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=:x))
    q = ones(ComplexF64, dp0.global_dof_count, 1)
    results = Dict(convention => B.with_phasor_convention(convention) do
        (route_operators(:scalar, mesh, p1, dp0, k, rule, :x, singular; plan=plan),
         fused_system(:simd, mesh, p1, dp0, q, k, rule, :x, singular, identity; plan=plan))
    end for convention in (B.NEGATIVE_TIME_PHASOR, B.POSITIVE_TIME_PHASOR))
    negative, positive = results[B.NEGATIVE_TIME_PHASOR], results[B.POSITIVE_TIME_PHASOR]
    for (a, b) in zip(operator_tuple(positive[1]), operator_tuple(negative[1]))
        @test relative(a, conj.(b)) < 1e-13
    end
    @test relative(positive[2].matrix, conj.(negative[2].matrix)) < 1e-13
    @test relative(positive[2].rhs, conj.(negative[2].rhs)) < 1e-13
    # The near-field blocks themselves conjugate with the wavenumber's sign.
    for index in (1, length(plan.moments.selection.pairs))
        a = B.near_correction_static_blocks(plan.moments, index, k)
        b = B.near_correction_static_blocks(plan.moments, index, -k)
        @test all(relative(x, conj.(y)) < 1e-14 for (x, y) in zip(a, b))
    end
end

@testset "static near correction: contracted blocks reuse the plan's buffers" begin
    mesh = case_mesh(:off)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    k = 2pi * 800 / 343
    plan = B.build_near_correction_static_plan(mesh, :off; k_max=k)
    count = length(plan.moments.selection.pairs)
    zero_operators() = (single_layer=zeros(ComplexF64, p1.global_dof_count, dp0.global_dof_count),
        double_layer=zeros(ComplexF64, p1.global_dof_count, p1.global_dof_count),
        adjoint_double_layer=zeros(ComplexF64, p1.global_dof_count, dp0.global_dof_count),
        hypersingular=zeros(ComplexF64, p1.global_dof_count, p1.global_dof_count))
    first = zero_operators()
    @test B.near_correction_static_add_operators!(first, plan, p1, dp0, k) == count
    @test length(plan.block_buffers) == 1
    buffer = only(plan.block_buffers)
    # The next frequency contracts into the same buffer, and the same k gives the same blocks.
    second = zero_operators()
    B.near_correction_static_add_operators!(second, plan, p1, dp0, k)
    @test only(plan.block_buffers) === buffer
    @test all(a == b for (a, b) in zip(operator_tuple(first), operator_tuple(second)))
    @test (@allocated B.near_correction_static_add_operators!(second, plan, p1, dp0, 0.5k)) < sizeof(buffer) / 4
    # Concurrent callers (a sweep pipeline's producer and the sweep) take a buffer each.
    results = fetch.([Threads.@spawn begin
        out = zero_operators()
        for _ in 1:20
            B.near_correction_static_add_operators!(out, plan, p1, dp0, k)
        end
        out
    end for _ in 1:4])
    for out in results
        @test all(a ≈ 20 .* b for (a, b) in zip(operator_tuple(out), operator_tuple(first)))
    end
    @test 1 <= length(plan.block_buffers) <= 2
end

@testset "static near correction: refusals name the remedy" begin
    mesh = case_mesh(:off)
    p1, dp0 = B.build_p1_space(mesh), B.build_dp0_space(mesh)
    rule = B.triangle_rule(Float64, 2)
    k = 2pi * 500 / 343
    plan = B.build_near_correction_static_plan(mesh, :off; k_max=k)
    message(f) = try
        f(); ""
    catch error
        sprint(showerror, error)
    end
    # CUDA and ROCm do not implement the scheme.
    for backend in (:cuda, :rocm)
        text = message(() -> B.assemble_regular_galerkin_operators(mesh, p1, dp0, k, rule; backend=backend, near_static=plan))
        @test occursin("BEAT CPU and BEAT Metal only", text) && occursin("Choose CPU or Metal", text)
        @test B.near_correction_static_backend_refusal(backend) !== nothing
    end
    @test B.near_correction_static_backend_refusal(:cpu) === nothing
    # A plan for another mesh, symmetry or element subset.
    other = B.build_near_correction_static_plan(case_mesh(:x), :x; k_max=k)
    @test occursin("Prepare it for this mesh", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; near_static=other)))
    @test occursin("same symmetry", message(() -> B.build_beat_cpu_assembly_cache(
        mesh, p1, dp0, rule; symmetry_mode=:x, near_static=plan)))
    @test occursin("partial element set", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; element_indices=1:10, near_static=plan)))
    # A cache built without the plan, or for another plan.
    bare = B.build_beat_cpu_assembly_cache(mesh, p1, dp0, rule; singular_order=4)
    @test occursin("different static near correction", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; singular_order=4, cpu_cache=bare, near_static=plan)))
    # The tensor correction and the static one together.
    near = B.build_near_correction_cache(mesh, [(1, 40)], 6)
    @test occursin("pass one of them", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; near_static=plan, near_correction_cache=near)))
    # Without the singular corrections P's touching pairs would stand alone.
    @test occursin("skip_singular=false", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; skip_singular=true, near_static=plan)))
    # Beyond the moment cache's k_max.
    @test occursin("exceeds the cache's k_max", message(() -> B.assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, 2k, rule; skip_singular=false, singular_order=4, near_static=plan)))
    # Request options.
    options(pairs...) = Dict{String,Any}("near_correction_enabled" => true, pairs...)
    @test B.near_correction_static_options(Dict{String,Any}()) === nothing
    @test B.near_correction_static_options(Dict{String,Any}("near_correction_enabled" => false)) === nothing
    defaults = B.near_correction_static_options(options())
    @test defaults == (separation=0.5, singular_closeness=0.3, tier1_separation=0.1, tier1_closeness=0.15, skip_above_band=false)
    @test B.near_correction_static_options(options("near_correction_separation" => 0.05)).tier1_separation == 0.05
    @test occursin("implements \"static\"", message(() -> B.near_correction_static_options(
        options("near_correction_scheme" => "tensor"))))
    @test occursin("tensor near-pair correction", message(() -> B.near_correction_static_options(
        options("near_correction_cutoff" => 2.0))))
    @test occursin("above 0 and at most 2", message(() -> B.near_correction_static_options(
        options("near_correction_singular_closeness" => -1))))
    @test occursin("true or false", message(() -> B.near_correction_static_options(
        Dict{String,Any}("near_correction_enabled" => "yes"))))
end

end
