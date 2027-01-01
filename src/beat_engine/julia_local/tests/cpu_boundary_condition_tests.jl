# Formulations, absorbing walls and infinite baffles on the CPU, against plane
# waves in a tube, energy balance and the known end correction of a flanged
# pipe. Standalone or after runtests.jl.
module CpuBoundaryConditionTests

using Test
using StaticArrays
using LinearAlgebra

if isdefined(Main, :BeatEngineCore)
    using ..BeatEngineCore
else
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
    using .BeatEngineCore
end
const Core_ = BeatEngineCore

const LENGTH = 0.2
const RADIUS = 0.05
const WALL, PISTON, MOUTH = 1, 2, 3
const FORMULATIONS = (:standard, :complex_k, :burton_miller)

# A quarter of a closed tube along z: piston at z = -LENGTH, mouth at z = 0,
# normals into the cavity. Reflecting it gives a full tube with the same panels.
function quarter_tube(::Type{T}; around=4, across=4, rings=range(-LENGTH, 0; length=17)) where {T}
    vertices = SVector{3,T}[]
    index = Dict{NTuple{3,Int},Int}()
    function vertex(x, y, z)
        key = round.(Int, (x, y, z) .* 1e7)
        return get!(index, key) do
            push!(vertices, SVector{3,T}(x, y, z))
            length(vertices)
        end
    end
    faces, tags = NTuple{3,Int}[], Int[]
    function triangle(a, b, c, inward, tag)
        a, b, c = vertex(a...), vertex(b...), vertex(c...)
        length(Set((a, b, c))) == 3 || return
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        flip = dot(cross(vb - va, vc - va), SVector{3,T}(inward...)) < 0
        push!(faces, flip ? (a, c, b) : (a, b, c))
        push!(tags, tag)
    end
    # Exact zeros on the symmetry planes.
    direction(i) = i == 0 ? (1.0, 0.0) : i == around ? (0.0, 1.0) : reverse(sincos(pi / 2 * i / around))
    at(r, i, z) = (r * direction(i)[1], r * direction(i)[2], z)
    for i in 1:around
        middle = direction(i) .+ direction(i - 1)
        for (z0, z1) in zip(rings, rings[2:end])
            a, b, c, d = at(RADIUS, i - 1, z0), at(RADIUS, i, z0), at(RADIUS, i, z1), at(RADIUS, i - 1, z1)
            triangle(a, b, c, (-middle[1], -middle[2], 0), WALL)
            triangle(a, c, d, (-middle[1], -middle[2], 0), WALL)
        end
        for (z, inward, tag) in ((-LENGTH, 1, PISTON), (0.0, -1, MOUTH)), n in 1:across
            r0, r1 = RADIUS * (n - 1) / across, RADIUS * n / across
            triangle(at(r0, i - 1, z), at(r1, i - 1, z), at(r1, i, z), (0, 0, inward), tag)
            triangle(at(r0, i - 1, z), at(r1, i, z), at(r0, i, z), (0, 0, inward), tag)
        end
    end
    return BoundaryMesh(vertices, faces, tags)
end

function reflected_tube(quarter::BoundaryMesh{T}, copies=((1, 1), (1, -1), (-1, 1), (-1, -1))) where {T}
    vertices, faces, tags = SVector{3,T}[], NTuple{3,Int}[], Int[]
    index = Dict{NTuple{3,Int},Int}()
    for (sx, sy) in copies
        mapped = [get!(index, round.(Int, (v[1] * sx, v[2] * sy, v[3]) .* 1e7)) do
            push!(vertices, SVector{3,T}(v[1] * sx, v[2] * sy, v[3]))
            length(vertices)
        end for v in quarter.vertices]
        for (face, tag) in zip(quarter.faces, quarter.physical_tags)
            a, b, c = mapped[face[1]], mapped[face[2]], mapped[face[3]]
            push!(faces, sx * sy > 0 ? (a, b, c) : (a, c, b))
            push!(tags, tag)
        end
    end
    return BoundaryMesh(vertices, faces, tags)
end

relative(a, b) = norm(a - b) / norm(b)

struct Case{T}
    mesh::BoundaryMesh{T}
    symmetry::Symbol
    p1
    dp0
    rule
    identities
    field_cache
end

function Case(mesh::BoundaryMesh{T}, symmetry) where {T}
    p1, dp0, rule = build_p1_space(mesh), build_dp0_space(mesh), triangle_rule(T, 4)
    identity(trial) = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, trial; symmetry_mode=symmetry)
    return Case{T}(mesh, symmetry, p1, dp0, rule, (identity(:p1), identity(:dp0)),
        build_field_evaluation_cache(mesh, rule; symmetry_mode=symmetry))
end

tagged(case, tag) = findall(==(tag), case.mesh.physical_tags)
panel_pressure(case, p, e) = sum(p[v] for v in case.mesh.faces[e]) / 3
area_mean(case, values, elements) =
    sum(case.mesh.areas[e] * values(e) for e in elements) / sum(case.mesh.areas[e] for e in elements)

# Unit dp/dn on the piston.
function solve(case::Case{T}, k; formulation, kernel=:simd, admittance=Dict{Int,Any}(), baffled=false, singular_order=4, options...) where {T}
    q = Complex{T}[tag == PISTON for tag in case.mesh.physical_tags, _ in 1:1]
    ratio = isempty(admittance) ? nothing : Complex{T}[
        -im * outgoing_wavenumber(T(k)) * get(admittance, tag, 0) for tag in case.mesh.physical_tags
    ]
    system = assemble_burton_miller_neumann_system_cpu(
        case.mesh, case.p1, case.dp0, q, T(k), case.rule; identity_p1_p1=case.identities[1], identity_p1_dp0=case.identities[2],
        singular_order, symmetry_mode=case.symmetry, regular_kernel=kernel, singular_kernel=kernel,
        formulation, wall_ratio=ratio, aperture=baffled ? tagged(case, MOUTH) : nothing, options...,
    )
    p = system.matrix \ system.rhs
    total = beat_cpu_total_neumann(system, p, q, case.p1, case.dp0, ratio)
    return (p=p[:, 1], q=total[:, 1], system=system)
end

# Power entering the cavity through `elements`, up to a common factor.
power(case, s, k, elements) =
    sum(case.mesh.areas[e] * imag(conj(panel_pressure(case, s.p, e)) * s.q[e]) for e in elements) / k

# A tube of length L closed by `admittance`: p / (dp/dn) at the piston, and the
# part of the piston's power that reaches the end.
function plane_wave_tube(k, admittance; shift=0.0)
    wave = k * (1 + im * shift)
    # p = a exp(i K x) + b exp(-i K x), dp/dx = 1 at 0 and i k admittance p at L.
    grow, fall = exp(im * wave * LENGTH), exp(-im * wave * LENGTH)
    end_ratio = im * k * admittance
    a, b = [im*wave -im*wave; (im*wave-end_ratio)*grow (-im*wave-end_ratio)*fall] \ [1, 0]
    end_pressure = a * grow + b * fall
    return (ratio=a + b, delivered=k * real(admittance) * abs2(end_pressure) / imag(conj(a + b)))
end

const QUARTER = quarter_tube(Float64)
const FULL = reflected_tube(QUARTER)
const QUARTER_CASE = Case(QUARTER, :xy)
const FULL_CASE = Case(FULL, :off)

@testset "CPU formulation names" begin
    @test beat_cpu_formulation(" Complex_K ") === :complex_k
    @test_throws ErrorException beat_cpu_formulation("chief")
    @test_throws ErrorException solve(QUARTER_CASE, 6.0; formulation=:complex_k, complex_k_shift=0.0)
end

@testset "tube with an absorbing end, $formulation" for formulation in FORMULATIONS
    shift = formulation === :complex_k ? Core_.BEAT_CPU_COMPLEX_K_SHIFT : 0.0
    for k in (6.0, 20.0), admittance in (1.0, 0.3, 0.2 + 0.4im), kernel in (:simd, :scalar)
        s = solve(QUARTER_CASE, k; formulation, kernel, admittance=Dict(MOUTH => admittance))
        ratio = area_mean(QUARTER_CASE, e -> panel_pressure(QUARTER_CASE, s.p, e), tagged(QUARTER_CASE, PISTON))
        expected = plane_wave_tube(k, admittance; shift)
        @test abs(ratio - expected.ratio) < 0.02 * abs(expected.ratio)
        # The wall takes in what the piston gives out, less what a complex wavenumber damps.
        given = power(QUARTER_CASE, s, k, tagged(QUARTER_CASE, PISTON))
        taken = -power(QUARTER_CASE, s, k, tagged(QUARTER_CASE, MOUTH))
        @test taken > 0
        @test abs(taken / given - expected.delivered) < 0.01
    end
end

@testset "lined side wall takes in the piston's power, $formulation" for formulation in FORMULATIONS
    s = solve(QUARTER_CASE, 12.0; formulation, admittance=Dict(WALL => 0.1))
    given = power(QUARTER_CASE, s, 12.0, tagged(QUARTER_CASE, PISTON))
    taken = -power(QUARTER_CASE, s, 12.0, tagged(QUARTER_CASE, WALL))
    @test given > 0
    @test abs(taken - given) < (formulation === :complex_k ? 0.1 : 0.01) * given
end

@testset "tube in an infinite baffle, $formulation" for formulation in FORMULATIONS
    case = QUARTER_CASE
    baffle = validate_baffle_aperture(case.mesh, tagged(case, MOUTH), case.symmetry)
    @test baffle.normal ≈ SVector(0, 0, -1)
    for kernel in (:simd, :scalar), k in (2.0, 20.0)
        s = solve(case, k; formulation, kernel, baffled=true)
        # The far field over the front hemisphere carries the piston's power.
        distance, count = 50.0, 400
        cosines = [(i - 0.5) / count for i in 1:count]
        points = [SVector(distance * sqrt(1 - c^2), 0.0, distance * c) for c in cosines]
        field = evaluate_baffle_field_cpu(points, case.mesh, tagged(case, MOUTH), baffle, s.q, k, case.field_cache; kernel)
        radiated = 2pi * distance^2 * sum(abs2, field) / count
        given = 4 * power(case, s, k, tagged(case, PISTON)) # the full tube, from its quarter
        @test abs(radiated - given) < (formulation === :complex_k ? 0.15 : 0.02) * given
        behind = evaluate_baffle_field_cpu([SVector(0.0, 0.0, -1.0)], case.mesh, tagged(case, MOUTH), baffle, s.q, k, case.field_cache; kernel)
        @test iszero(only(behind))
        # A flanged pipe is acoustically 0.8217 radii longer at low frequency.
        if k == 2.0
            ratio = area_mean(case, e -> panel_pressure(case, s.p, e), tagged(case, PISTON))
            added = atan(-real(ratio) * k) / k - LENGTH
            @test abs(added / RADIUS - 0.8217) < 0.04
        end
    end
end

@testset "quarter tube matches the full tube, $formulation" for formulation in FORMULATIONS
    points = [SVector(0.0, 0.0, 1.0), SVector(0.7, 0.0, 0.7)]
    for far_pairs in (false, true), k in (6.0, 60.0)
        solved = map((QUARTER_CASE, FULL_CASE)) do case
            # Reflected faces start at another corner, which the touching-pair rule
            # sees until it converges: 2e-4 at order 4, 7e-7 at order 8.
            s = solve(case, k; formulation, baffled=true, far_pairs, singular_order=8, admittance=Dict(WALL => 0.1))
            aperture = tagged(case, MOUTH)
            baffle = validate_baffle_aperture(case.mesh, aperture, case.symmetry)
            (s.p, evaluate_baffle_field_cpu(points, case.mesh, aperture, baffle, s.q, k, case.field_cache))
        end
        # The reflected mesh lists the quarter's vertices first.
        count = length(solved[1][1])
        # The two list different panels per block, so far pairs differ by their own error.
        tolerance = far_pairs ? 5e-4 : 5e-6
        @test norm(solved[1][1] - solved[2][1][1:count]) < tolerance * norm(solved[1][1])
        @test norm(solved[1][2] - solved[2][2]) < tolerance * norm(solved[1][2])
    end
end

@testset "boundary conditions follow the phasor convention, $formulation" for formulation in FORMULATIONS
    run() = solve(QUARTER_CASE, 6.0; formulation, baffled=true, admittance=Dict(WALL => 0.1)).p
    @test with_phasor_convention(run, "exp(+i omega t)") ≈ conj(run()) rtol = 1e-10
end

@testset "field on the baffle plane survives rounding" begin
    case = Case(quarter_tube(Float32), :xy)
    s = solve(case, 6f0; formulation=:standard, baffled=true)
    aperture = tagged(case, MOUTH)
    baffle = validate_baffle_aperture(case.mesh, aperture, case.symmetry)
    at(z) = only(evaluate_baffle_field_cpu([SVector(1f0, 0f0, z)], case.mesh, aperture, baffle, s.q, 6f0, case.field_cache))
    @test at(-1f-7) ≈ at(0f0) rtol = 1e-4
    @test !iszero(at(0f0)) && iszero(at(-1f-2))
end

@testset "coarse mouth panels take higher orders" begin
    case = QUARTER_CASE
    aperture, k = tagged(case, MOUTH), 500.0
    elements = Core_._beat_cpu_element_data(case.mesh, case.p1, case.dp0)
    images = collect(symmetry_image_transforms(:xy))
    layer(order; options...) = Core_._beat_cpu_aperture_single_layer(case.mesh, elements, aperture, k, order, images; options...)
    fine = layer(12; large_panels=large_panel_plan(LargePanelRules(case.mesh, 12), k))
    planned = layer(4; large_panels=large_panel_plan(LargePanelRules(case.mesh, 4), k))
    @test relative(planned, fine) < 0.3 * relative(layer(4), fine)
    @test relative(planned, fine) < 5e-3
    # A negative k, for exp(+i omega t), takes the same orders.
    reversed = Core_._beat_cpu_aperture_single_layer(case.mesh, elements, aperture, -k, 4, images;
        large_panels=large_panel_plan(LargePanelRules(case.mesh, 4), k))
    @test relative(reversed, conj(planned)) < 1e-12
end

# Outward tubes standing 0.1 above the ground: the X >= 0 half, and the whole.
function tubes_above_ground(::Type{T}) where {T}
    quarter = quarter_tube(T)
    half = reflected_tube(quarter, ((1, 1), (1, -1)))
    raise(m) = BoundaryMesh([v + SVector{3,T}(0, 0.15, 0) for v in m.vertices], [(a, c, b) for (a, b, c) in m.faces], m.physical_tags)
    return raise(half), raise(reflected_tube(half, ((1, 1), (-1, 1))))
end

@testset "half a tube over ground matches the whole, $formulation" for formulation in FORMULATIONS
    half, whole = tubes_above_ground(Float64)
    points = [SVector(0.0, 0.5, 1.0), SVector(0.7, 0.1, 0.7)]
    solved = map((Case(half, :x_ground), Case(whole, :ground))) do case
        s = solve(case, 6.0; formulation, singular_order=8, admittance=Dict(WALL => 0.1))
        p = s.p
        (p, evaluate_galerkin_field_cpu(points, case.mesh, p, s.q, 6.0, case.field_cache),
            Core_.physical_copy_count(case.symmetry) * power(case, s, 6.0, tagged(case, PISTON)))
    end
    count = length(solved[1][1])
    @test relative(solved[1][1], solved[2][1][1:count]) < 1e-4
    @test relative(solved[1][2], solved[2][2]) < 1e-4
    @test solved[1][3] ≈ solved[2][3] rtol = 1e-4
end

@testset "baffle geometry checks" begin
    mesh = QUARTER
    aperture = findall(==(MOUTH), mesh.physical_tags)
    @test_throws "ground plane" validate_baffle_aperture(mesh, aperture, :ground)
    @test_throws "ground plane" validate_baffle_aperture(mesh, aperture, :x_ground)
    @test_throws "whole mouth" validate_baffle_aperture(mesh, aperture[2:end], :xy)
    @test_throws "closed" validate_baffle_aperture(mesh, aperture, :off)
    # Turned sideways, the mouth faces its own reflection across x = 0.
    sideways = BoundaryMesh([SVector(0.01 + v[3] + LENGTH, v[2], -v[1]) for v in FULL.vertices], FULL.faces, FULL.physical_tags)
    @test_throws "one plane" validate_baffle_aperture(sideways, findall(==(MOUTH), FULL.physical_tags), :x)
    outward = BoundaryMesh(mesh.vertices, [(a, c, b) for (a, b, c) in mesh.faces], mesh.physical_tags)
    @test_throws "behind the aperture" validate_baffle_aperture(outward, aperture, :xy)
    @test_throws "flat" validate_baffle_aperture(mesh, findall(==(WALL), mesh.physical_tags), :xy)
    @test_throws "prescribed velocity" solve(QUARTER_CASE, 6.0; formulation=:standard, baffled=true, admittance=Dict(MOUTH => 1.0))
end

@testset "fast exponential, $T" for T in (Float32, Float64)
    values = T.(vcat(0.0, -exp10.(range(-8, log10(T === Float32 ? 80 : 600); length=2000))))
    @test maximum(abs(Core_._beat_cpu_fast_exp(x) / exp(x) - 1) for x in values) < 4 * eps(T)
end

# Fine enough for blocks that are far apart, with one ring long enough to need a
# finer rule at the highest wavenumber.
const FINE_CASE = Case(quarter_tube(Float64; around=8, across=4, rings=[-LENGTH; range(-LENGTH + 0.06, 0; length=30)]), :xy)

@testset "far pairs are on unless switched off" begin
    setting(value) = withenv(beat_cpu_far_pairs, "BLAB_BEAT_CPU_FAR_PAIRS" => value)
    @test setting(nothing) && setting("on") && !setting("off")
    @test_throws "must be on or off" setting("maybe")
end

@testset "far pairs, $formulation" for formulation in FORMULATIONS
    case = FINE_CASE
    options = (; formulation, baffled=true, admittance=Dict(WALL => 0.1))
    for k in (6.0, 110.0)
        large_panels = large_panel_plan(LargePanelRules(case.mesh, 4), k)
        @test (large_panels !== nothing) == (k == 110.0)
        base = solve(case, k; options..., large_panels, far_pairs=false)
        far = solve(case, k; options..., large_panels, far_pairs=true)
        # The three-point rule must be in use, and must not matter.
        @test relative(far.system.matrix, base.system.matrix) > 1e-12
        @test relative(far.p, base.p) < 5e-4
        @test relative(far.q, base.q) < 1e-3
    end
    # Every pair is electrically large here, so the base rule is used throughout.
    base = solve(case, 400.0; options..., far_pairs=false)
    far = solve(case, 400.0; options..., far_pairs=true)
    @test relative(far.system.matrix, base.system.matrix) < 1e-12
end

@testset "SIMD and scalar systems agree, $T, $formulation" for T in (Float32, Float64), formulation in FORMULATIONS
    case = T === Float64 ? QUARTER_CASE : Case(quarter_tube(Float32), :xy)
    options = (; formulation, baffled=true, admittance=Dict(WALL => 0.1))
    simd = solve(case, 20.0; options..., kernel=:simd).system
    scalar = solve(case, 20.0; options..., kernel=:scalar).system
    tolerance = T === Float32 ? 2e-6 : 1e-13
    @test relative(simd.matrix, scalar.matrix) < tolerance
    @test relative(simd.rhs, scalar.rhs) < tolerance
end

@testset "standard formulation matches the separate operators" begin
    case, k = QUARTER_CASE, 6.0
    operators = assemble_regular_galerkin_operators(
        case.mesh, case.p1, case.dp0, k, case.rule;
        skip_singular=false, singular_order=4, symmetry_mode=case.symmetry, backend=:cpu,
    )
    q = ComplexF64[tag == PISTON for tag in case.mesh.physical_tags, _ in 1:1]
    system = solve(case, k; formulation=:standard).system
    @test relative(system.matrix, 0.5 .* case.identities[1] .- operators.double_layer) < 1e-12
    @test relative(system.rhs, -(operators.single_layer * q)) < 1e-12
end

@testset "complex wavenumber tends to the standard equation" begin
    standard = solve(QUARTER_CASE, 6.0; formulation=:standard).p
    errors = [relative(solve(QUARTER_CASE, 6.0; formulation=:complex_k, complex_k_shift=s).p, standard) for s in (1e-3, 1e-5)]
    @test errors[2] < 1e-3
    @test 50 < errors[1] / errors[2] < 200
end

end
