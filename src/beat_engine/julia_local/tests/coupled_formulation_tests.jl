# The standard and complex_k equations in the exterior half of a coupled solve.
isdefined(@__MODULE__, :BeatEngineCoupled) || include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupled.jl"))
isdefined(@__MODULE__, :CONDENSED_FIXTURE_ROOT) || include(joinpath(@__DIR__, "coupled_condensed_test_setup.jl"))
isdefined(@__MODULE__, :BeatEngineInterfaceRadiation) ||
    include(joinpath(@__DIR__, "..", "src", "BeatEngineInterfaceRadiation.jl"))

module CoupledFormulationTests
using Test, LinearAlgebra, StaticArrays
using ..BeatEngineCore, ..BeatEngineCoupled, ..BeatEngineCoupledCondensed
using ..BeatEngineInterfaceRadiation: interface_radiation_traces

const Core_ = BeatEngineCore
const FIXTURES = joinpath(@__DIR__, "fixtures")
const SOUND_SPEED, DENSITY = 343.0, 1.21
relative(a, b) = norm(ComplexF64.(a) .- ComplexF64.(b)) / norm(ComplexF64.(b))

struct Model{T,M}
    fem::VolumeMesh{T}
    bem::BoundaryMesh{T}
    map::M
    driver::ElectrodynamicTransducer{T}
end

function Model(::Type{T}) where {T}
    fem = load_gmsh41_volume(joinpath(FIXTURES, "femvolume.msh"), T(0.001))
    bem = load_gmsh22_with_tags(joinpath(FIXTURES, "exterior_conforming.msh"), T(0.001))
    map = build_conforming_interface_map(fem, bem, physical_tag(fem, 2, "Interface"), 2)
    driver = ElectrodynamicTransducer{T}(
        "driver", [physical_tag(fem, 2, "Radiator")], [1.0], [1], [-1.0], SVector{3,T}(0, 0, 1),
        2.0, 1, 6.0, 0.0005, 7.0, 0.015, 0.0005, 1.0,
    )
    return Model(fem, bem, map, driver)
end

build(f, model::Model{T}, hz; driven=true, options...) where {T} = f(
    model.fem, model.bem, model.map, T(hz), T(SOUND_SPEED), T(DENSITY);
    transducers=driven ? [model.driver] : ElectrodynamicTransducer{T}[], options...,
)

voltage(::Type{T}) where {T} = [(kind=:voltage, radiator_tag=0, transducer_index=1, amplitude=Complex{T}(2.83, 0))]

# `read` sees the built system and its solution before both are released.
function condensed(read, model::Model{T}, hz; options...) where {T}
    system = build(build_condensed_coupled_system, model, hz; options...)
    try
        return read(system, only(solve_condensed_coupled_excitations(system, voltage(T))))
    finally
        release_condensed_coupled_system!(system)
    end
end

function monolithic(read, model::Model{T}, hz; options...) where {T}
    system = build(build_coupled_system, model, hz; validation_diagnostics=false, options...)
    try
        return read(system, only(solve_coupled_excitations(system, voltage(T))))
    finally
        release_coupled_system!(system)
    end
end

traces(system, s) = (
    fem=s.fem_pressure, bem=s.bem_pressure, flux=s.interface_flux,
    velocity=s.diaphragm_velocity, current=s.voice_coil_current,
)

const MODEL = Model(Float64)

@testset "coupled pressure equation matches the separate operators, $symmetry" for symmetry in (:off, :x, :xy, :ground)
    # x and xy touch their mirror planes, without faces in them; ground stands clear of the floor at y = 0.
    low = [minimum(v[axis] for v in MODEL.bem.vertices) for axis in 1:2]
    touching = symmetry === :x ? (1,) : symmetry === :xy ? (1, 2) : ()
    shift = SVector(ntuple(axis -> axis == 3 ? 0.0 : (axis in touching ? 0.0 : 0.01) - low[axis], 3))
    vertices = [v + shift for v in MODEL.bem.vertices]
    kept = [!any(all(abs(vertices[i][axis]) < 1e-12 for i in face) for axis in touching) for face in MODEL.bem.faces]
    @test all(any(abs(vertices[i][axis]) < 1e-12 for face in MODEL.bem.faces[kept] for i in face) for axis in touching)
    mesh = BoundaryMesh(vertices, MODEL.bem.faces[kept], MODEL.bem.physical_tags[kept])
    p1, dp0, rule = build_p1_space(mesh), build_dp0_space(mesh), triangle_rule(Float64, 2)
    k = 2pi * 700 / SOUND_SPEED
    operators = assemble_regular_galerkin_operators_cpu(
        mesh, p1, dp0, k, rule; skip_singular=false, singular_order=2, symmetry_mode=symmetry,
    )
    identities = (
        identity_p1_p1=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :p1; symmetry_mode=symmetry),
        identity_p1_dp0=assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, :dp0; symmetry_mode=symmetry),
    )
    prepared = (; p1, dp0, rule, identities..., singular_cache=nothing, cpu_assembly_cache=nothing, symmetry_mode=symmetry)
    lhs = 0.5 .* identities.identity_p1_p1 .- operators.double_layer
    for regular_kernel in (:scalar, :simd)
        equation(formulation; options...) = Core_.assemble_coupled_pressure_equation_cpu(
            mesh, prepared, k, 2; formulation, regular_kernel, options...,
        )
        standard = equation(:standard)
        @test relative(standard.lhs, lhs) < 1e-12
        @test relative(standard.rhs_operator, -operators.single_layer) < 1e-12
        # The shift is the only difference, and its effect is first order in it.
        errors = [relative(equation(:complex_k; complex_k_shift).rhs_operator, standard.rhs_operator)
                  for complex_k_shift in (1e-3, 1e-5)]
        @test 0 < errors[2] < 1e-4
        @test errors[1] / errors[2] ≈ 100 rtol = 0.05
        # R itself agrees with R applied to a drive.
        drive = reshape(ComplexF64[cis(0.37i) for i in eachindex(mesh.faces)], :, 1)
        for formulation in (:standard, :complex_k)
            applied = assemble_burton_miller_neumann_system_cpu(
                mesh, p1, dp0, drive, k, rule; identities..., singular_order=2, symmetry_mode=symmetry,
                regular_kernel, singular_kernel=regular_kernel, formulation,
            )
            @test relative(equation(formulation).rhs_operator * drive, applied.rhs) < 1e-12
        end
    end
    @test_throws "already hold" assemble_burton_miller_neumann_system_cpu(
        mesh, p1, dp0, Core_._beat_cpu_operator_sources(Float64, dp0), k, rule; identities..., singular_order=2,
        symmetry_mode=symmetry, formulation=:standard, wall_ratio=zeros(ComplexF64, length(mesh.faces)),
    )
    @test_throws "not a pressure equation" Core_.assemble_coupled_pressure_equation_cpu(
        mesh, prepared, k, 2; formulation=:burton_miller,
    )
end

@testset "condensed and full coupled systems agree, $bem_formulation" for bem_formulation in (:standard, :complex_k)
    options = (; bem_formulation, quadrature_order=2, singular_order=2, cpu_regular_kernel=:simd)
    full = monolithic(traces, MODEL, 500.0; options...)
    reduced = condensed(MODEL, 500.0; options...) do system, solution
        @test system.bem_formulation === bem_formulation
        @test system.wavenumber == 2pi * 500 / SOUND_SPEED
        traces(system, solution)
    end
    for name in keys(full)
        @test relative(reduced[name], full[name]) < 1e-8
    end
    # A sweep may assemble the exterior half ahead; it must be the same equation.
    cache = prepare_condensed_coupled_cache(
        MODEL.fem, MODEL.bem, MODEL.map; quadrature_order=2, singular_order=2, bem_backend=:cpu,
        retained_fem_vertices=sort(unique(vcat(MODEL.map.fem_vertex_indices,
            (v for (face, tag) in zip(MODEL.fem.boundary_faces, MODEL.fem.boundary_physical_tags)
             if tag == only(MODEL.driver.fem_boundary_tags) for v in face)...))),
    )
    try
        ahead = assemble_condensed_bem_operators(
            MODEL.bem, cache, 500.0, SOUND_SPEED; singular_order=2, cpu_regular_kernel=:simd, bem_formulation,
        )
        @test condensed(traces, MODEL, 500.0; options..., cache, bem_operators=() -> ahead).bem ≈ reduced.bem rtol = 1e-12
        @test_throws "was needed" condensed(traces, MODEL, 500.0; options..., bem_formulation=:burton_miller,
            cache, bem_operators=() -> ahead)
        @test_throws "was needed" Core_.with_phasor_convention(POSITIVE_TIME_PHASOR) do
            condensed(traces, MODEL, 500.0; options..., cache, bem_operators=() -> ahead)
        end
        bem_formulation === :complex_k && @test_throws "was needed" condensed(
            traces, MODEL, 500.0; options..., complex_k_shift=0.05, cache, bem_operators=() -> ahead,
        )
    finally
        release_condensed_coupled_cache!(cache)
    end
end

# The share of the interface area that belongs to each of its vertices.
function interface_vertex_areas(model)
    position = Dict(vertex => i for (i, vertex) in enumerate(model.map.fem_vertex_indices))
    areas, vertices = zeros(length(position)), model.fem.vertices
    for face in model.map.fem_face_indices
        a, b, c = model.fem.boundary_faces[face]
        share = norm(cross(vertices[b] - vertices[a], vertices[c] - vertices[a])) / 6
        foreach(vertex -> areas[position[vertex]] += share, (a, b, c))
    end
    return areas
end

@testset "coupled formulations agree away from resonances" begin
    areas = interface_vertex_areas(MODEL)
    for hz in (100.0, 500.0, 1000.0)
        options = (; quadrature_order=4, singular_order=4, cpu_regular_kernel=:simd)
        reference = condensed(traces, MODEL, hz; options...)
        for bem_formulation in (:standard, :complex_k)
            other = condensed(traces, MODEL, hz; options..., bem_formulation)
            gaps = map((a, b) -> relative(vec(a), vec(b)), (; other..., net_flux=[sum(areas .* vec(other.flux))]),
                (; reference..., net_flux=[sum(areas .* vec(reference.flux))]))
            println("COUPLED_FORMULATION ", hz, " Hz ", bem_formulation, " ", gaps)
            for name in (:fem, :bem, :velocity, :current, :net_flux)
                @test gaps[name] < 0.01
            end
            # Flux at single vertices is the least accurate quantity: it is singular at the
            # rim of the interface. The gap shrinks with the element size.
            @test gaps.flux < 0.12
        end
    end
end

@testset "single precision and the interface replay, $bem_formulation" for bem_formulation in (:standard, :complex_k)
    options = (; bem_formulation, quadrature_order=2, singular_order=2, cpu_regular_kernel=:simd)
    double = condensed(traces, MODEL, 500.0; options...)
    single = condensed(traces, Model(Float32), 500.0; options...)
    for name in keys(double)
        @test relative(single[name], double[name]) < 2e-3
    end
    # What the interface alone radiates, against the same from Burton-Miller's own matrices.
    replay(formulation) = condensed(
        MODEL, 500.0; options..., bem_formulation=formulation, retain_interface_radiation=true,
    ) do system, solution
        interface_radiation_traces(system, solution, [1:length(MODEL.map.fem_vertex_indices)]).pressure
    end
    @test relative(replay(bem_formulation), replay(:burton_miller)) < 0.02
end

@testset "coupled formulations follow the phasor convention, $bem_formulation" for bem_formulation in (:standard, :complex_k)
    options = (; bem_formulation, quadrature_order=2, singular_order=2, cpu_regular_kernel=:simd)
    negative, positive = (Core_.with_phasor_convention(
        () -> condensed(traces, MODEL, 500.0; options...), convention,
    ) for convention in (NEGATIVE_TIME_PHASOR, POSITIVE_TIME_PHASOR))
    for name in keys(negative)
        @test relative(positive[name], conj.(negative[name])) < 1e-10
    end
end

@testset "unsupported coupled formulations are refused" begin
    for backend in (:metal, :cuda, :rocm)
        @test_throws "needs the CPU backend" Core_.beat_coupled_formulation(:standard, backend)
        @test_throws "needs the CPU backend" build(build_coupled_system, MODEL, 500.0; bem_backend=backend, bem_formulation=:complex_k)
        @test Core_.beat_coupled_formulation("burton_miller", backend) === :burton_miller
    end
    @test_throws "needs the CPU backend" build(build_condensed_coupled_system, MODEL, 500.0; bem_backend=:metal, bem_formulation=:standard)
    @test_throws "must be one of" build(build_condensed_coupled_system, MODEL, 500.0; bem_formulation=:chief)
    @test_throws "complex_k_shift" build(build_condensed_coupled_system, MODEL, 500.0; bem_formulation=:complex_k, complex_k_shift=0.0)
end
end
