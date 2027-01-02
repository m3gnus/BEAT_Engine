# Run on Metal hardware under julia_metal (scripts/qualify_accelerator.py); unavailable hardware
# must not certify this gate. The static near correction through the compiled Metal worker
# bundle: the exterior sweep pipeline, the coupled sweep pipeline, rigid ground on the coupled
# route (which leaves the combined A/C assembly for the four operators), and the readiness
# announcement honouring the BLAB_METAL_* modes. Routes and blocks are checked against the CPU
# in metal_near_correction_routes_tests.jl; this file checks what the compiled driver wires up.
using Test, JSON, Base64, LinearAlgebra, StaticArrays
import Metal
using BeatEngineCompiledMetalBundle
const Bundle = BeatEngineCompiledMetalBundle
const V3 = SVector{3,Float64}
const BoundaryMesh = Bundle.BeatEngineCore.BoundaryMesh
include(joinpath(@__DIR__, "near_correction_static_helpers.jl"))
include(joinpath(@__DIR__, "large_panel_test_helpers.jl"))

@test Metal.functional()

"""Solve through the worker's own entry point; the result events, in frequency order."""
function solve(request)
    mktemp() do _, io
        redirect_stdout(io) do
            Bundle.solve_request(JSON.parse(JSON.json(request)); event_mode=true)
        end
        flush(io)
        seekstart(io)
        events = [JSON.parse(line) for line in eachline(io) if !isempty(line)]
        sort!([event["result"] for event in events if get(event, "type", nothing) == "result"];
            by=result -> Float64(result["freq_hz"]))
    end
end

"""Every complex output value of a solve, concatenated in frequency and output order."""
function values(results)
    out = ComplexF64[]
    for result in results, quantity in result["quantities"]
        v = quantity["values"]
        type = Dict("complex64" => ComplexF32, "complex128" => ComplexF64, "float32" => Float32,
            "float64" => Float64)[v["dtype"]]
        append!(out, ComplexF64.(reinterpret(type, base64decode(v["content_base64"]))))
    end
    return out
end

relative(a, b) = norm(a - b) / norm(b)
near_on(options) = merge!(options, Bundle.near_correction_workload_options())

"""An exterior request on the thin slab (P holds tier 1 and band pairs), ideal source, five frequencies."""
function slab_request(; backend="metal", near=true, precision="float32")
    request = Bundle.workload_request(slab_msh_file(slab_mesh(n=6, g=0.002)), "off")
    request["compiled_system"]["boundaries"][1]["group"]["tag"] = 1
    request["frequencies_hz"] = [300.0, 450.0, 600.0, 750.0, 900.0]
    merge!(request["solver_options"], Dict("bem_backend" => backend, "precision" => precision,
        "quadrature_order" => 2, "singular_order" => 4, "regular_quadrature_mode" => "fixed"))
    near && near_on(request["solver_options"])
    return request
end

@testset "Metal exterior sweep pipeline with the near correction" begin
    @test Threads.nthreads() > 1  # the pipeline needs a producer thread
    sequential = withenv(() -> solve(slab_request()), "BLAB_METAL_PIPELINE" => "0")
    pipelined = withenv(() -> solve(slab_request()), "BLAB_METAL_PIPELINE" => "1")
    @test all(r -> r["diagnostics"]["metal_pipeline"] == false, sequential)
    @test all(r -> r["diagnostics"]["metal_pipeline"] == true, pipelined)
    @test all(r -> r["diagnostics"]["near_correction"]["pairs"]["tier1_regular"] > 0, pipelined)
    # The overlap changes neither the assembly nor the solve's thread count: bit-identical.
    @test values(pipelined) == values(sequential)
    # The pipelined producer applied the correction: it moves the answer far above Float32
    # round-off on this slab, and agrees with BEAT CPU (Float64) to Float32 accuracy.
    off = withenv(() -> solve(slab_request(near=false)), "BLAB_METAL_PIPELINE" => "1")
    cpu = solve(slab_request(backend="cpu", precision="float64"))
    change, agreement = relative(values(pipelined), values(off)), relative(values(pipelined), values(cpu))
    @info "Metal exterior near correction on the slab" change agreement
    @test change > 1e-2 && agreement < 1e-3
end

@testset "Metal requests use finer panel rules from k*h = 6, CPU requests from 4" begin
    function request_at(kh, backend)
        request = slab_request(; backend, near=false)
        edge = maximum(Bundle.BeatEngineCore.LargePanelRules(slab_mesh(n=6, g=0.002)).max_edges)
        sound_speed = only(request["compiled_system"]["regions"])["sound_speed_m_per_s"]
        request["frequencies_hz"] = [kh * sound_speed / (2pi * edge)]
        return request
    end
    run(kh, backend, limit=nothing) = withenv(() -> solve(request_at(kh, backend)), "BLAB_BEAT_LARGE_PANEL_KH" => limit)
    correction(results) = only(results)["diagnostics"]["large_panel_correction"]
    between = run(5.0, "metal")
    @test only(between)["diagnostics"]["large_panel_max_kh"] ≈ 5.0 rtol = 1e-4
    @test correction(between) == "not_needed"
    @test correction(run(5.0, "cpu")) == "applied"
    @test correction(run(7.0, "metal")) == "applied"
    # The assembly and the field follow the report: the same numbers as with the rules off.
    @test values(between) == values(run(5.0, "metal", "0"))
    @test values(between) != values(run(5.0, "metal", "4"))
    # The request's own limit gives the numbers of the same limit from the environment.
    function requested(limit)
        request = request_at(5.0, "metal")
        request["solver_options"]["large_panel_kh_limit"] = limit
        return withenv(() -> solve(request), "BLAB_BEAT_LARGE_PANEL_KH" => nothing)
    end
    @test values(requested(6)) == values(between)
    @test values(requested(4)) == values(run(5.0, "metal", "4"))
end

@testset "A retained Metal field uses the Metal limit" begin
    mesh = slab_mesh(n=6, g=0.002)
    edge = maximum(Bundle.BeatEngineCore.LargePanelRules(mesh).max_edges)
    mktempdir() do directory
        arrays = Dict(
            "boundary_points_m" => Float32.(reduce(vcat, transpose.(collect.(mesh.vertices)))),
            "boundary_triangles" => reduce(vcat, [transpose(collect(Int64, face) .- 1) for face in mesh.faces]),
            "points_m" => Float32[0.05 0.02 0.3; 0.4 -0.1 0.2],
            "boundary_pressure" => ComplexF32[cis(0.4 * row) for row in eachindex(mesh.vertices)],
            "boundary_normal_derivative" => ComplexF32[cis(0.9 * row) for row in eachindex(mesh.faces)],
        )
        request = Dict{String,Any}(
            "domain_key" => basename(directory), "precision" => "float32", "bem_backend" => "metal",
            "symmetry" => "off", "field_quantity" => "pressure", "sound_speed_m_per_s" => 343.0,
            "frequency_hz" => 5.0 * 343.0 / (2pi * edge), "binary_array_schema_version" => 1,
            "binary_arrays" => Dict(name => _large_panel_binary_array(directory, name, values, Bundle)
                                   for (name, values) in arrays),
        )
        field(limit=nothing) = withenv("BLAB_BEAT_LARGE_PANEL_KH" => limit) do
            Array(Bundle.evaluate_bem_field_request(request, joinpath(directory, "request.json")))
        end
        requested(limit) = withenv("BLAB_BEAT_LARGE_PANEL_KH" => nothing) do
            own = merge(request, Dict("large_panel_kh_limit" => limit))
            Array(Bundle.evaluate_bem_field_request(own, joinpath(directory, "request.json")))
        end
        @test requested(6) == field()
        @test requested(4) == field("4") != field()
        @test field() == field("0")
        @test field() != field("4")
    end
end

"""BEAT's packaged coupled request (the frozen fixtures) on `backend`, optionally over rigid ground."""
function coupled_request(; backend="metal", near=true, ground=false, frequencies=[500.0, 1000.0])
    request = Bundle.coupled_workload_request(; bem_backend=backend)
    request["frequencies_hz"] = frequencies
    near && near_on(request["solver_options"])
    if ground
        # Lift the model 0.2 m above the y = 0 ground plane (it spans y = +-76 mm).
        for mesh in request["compiled_system"]["meshes"]
            mesh["translation_m"] = [0.0, 0.2, 0.0]
        end
        request["solver_options"]["symmetry"] = "ground"
        for output in request["outputs"]
            haskey(output["options"], "points_m") && (output["options"]["points_m"] = [[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]])
        end
    end
    return request
end

@testset "Metal coupled route over rigid ground with the near correction" begin
    on = solve(coupled_request(ground=true))
    off = solve(coupled_request(ground=true, near=false))
    cpu = solve(coupled_request(ground=true, backend="cpu"))
    for result in on
        d = result["diagnostics"]
        # The combined A/C kernels take no ground images: the route falls back to the four
        # operators, which exclude and add P like every other.
        @test d["coupled_bem_assembly"] == "operators"
        @test occursin("symmetry", something(d["coupled_bem_assembly_fallback_reason"], ""))
        @test d["near_correction"]["pairs"]["total"] > 0
    end
    # Smooth fixture: the correction is small (band pairs only) but applied ...
    @test values(on) != values(off)
    # ... and the Metal route agrees with the CPU route with it on, to Float32 accuracy.
    agreement = relative(values(on), values(cpu))
    @info "Metal coupled ground near correction" agreement change=relative(values(on), values(off))
    @test agreement < 1e-3
    # Without ground the same request takes the combined assembly.
    free = solve(coupled_request())
    @test all(r -> r["diagnostics"]["coupled_bem_assembly"] == "combined", free)
end

@testset "Metal coupled sweep pipeline with the near correction" begin
    frequencies = [400.0, 500.0, 600.0, 700.0, 800.0, 900.0]
    sequential = withenv(() -> solve(coupled_request(frequencies=frequencies)), "BLAB_COUPLED_SWEEP_PIPELINE" => "off")
    pipelined = withenv(() -> solve(coupled_request(frequencies=frequencies)), "BLAB_COUPLED_SWEEP_PIPELINE" => "on")
    @test !any(r -> r["diagnostics"]["coupled_sweep_pipeline"], sequential)
    @test any(r -> r["diagnostics"]["coupled_sweep_pipeline"], pipelined)
    @test all(r -> r["diagnostics"]["near_correction"]["pairs"]["total"] > 0, pipelined)
    # Same operators, same algebra: bit-identical, with the correction applied on the producer.
    @test values(pipelined) == values(sequential)
end

@testset "readiness advertises the scheme only where the solve would run it" begin
    schemes() = Bundle.worker_ready_announcement()["near_correction_schemes"]
    default = withenv(schemes, "BLAB_METAL_REGULAR_KERNEL_MODE" => nothing, "BLAB_METAL_SINGULAR_MODE" => nothing,
        "BLAB_METAL_ASSEMBLY_MODE" => nothing)
    @test default["cpu"] == ["static"] && default["metal"] == ["static"]
    for (key, value) in (("BLAB_METAL_REGULAR_KERNEL_MODE", "pair_atomic"), ("BLAB_METAL_SINGULAR_MODE", "host"),
                         ("BLAB_METAL_ASSEMBLY_MODE", "host_staged"))
        advertised = withenv(schemes, key => value)
        @test advertised["metal"] == [] && advertised["cpu"] == ["static"]
    end
end
