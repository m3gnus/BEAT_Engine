# Exercise the actual legacy/source driver JSON boundary, not a copied Dict.
module CpuRefinementDriverTests
using Test, JSON
using ..BeatEngineCore
include(joinpath(@__DIR__, "..", "BeatEngineDriver.jl"))

function capture_source_diagnostics(request)
    mktemp() do _, output
        redirect_stdout(output) do
            solve_request(request)
        end
        flush(output)
        seekstart(output)
        events = JSON.parse.(readlines(output))
        @test last(events)["type"] == "completed"
        only(event["result"]["diagnostics"] for event in events if event["type"] == "result")
    end
end

@testset "source/legacy refinement diagnostics reach result JSON" begin
    mktempdir() do directory
        mesh_path = joinpath(directory,"tetrahedron.msh")
        write(mesh_path,raw"""$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0.0 0.0 0.0
2 0.08 0.0 0.0
3 0.0 0.08 0.0
4 0.0 0.0 0.08
$EndNodes
$Elements
4
1 2 2 2 2 1 3 2
2 2 2 2 2 1 2 4
3 2 2 2 2 2 3 4
4 2 2 2 2 3 1 4
$EndElements
""")
        request = Dict("beat_engine_backend"=>"cpu", "frequencies_hz"=>[500.0],
            "config"=>Dict("mesh_file"=>mesh_path, "scale_factor"=>1.0,
                "tag_throat"=>2, "symmetry"=>"off", "min_angle"=>0.0,
                "max_angle"=>90.0, "step_size"=>30.0, "distance"=>2.0,
                "quadrature_order"=>3, "singular_order"=>3, "regular_quadrature_mode"=>"fixed"))
        withenv("BLAB_BEAT_FUSED_BM"=>"1", "BLAB_BEAT_DENSE_SOLVE"=>"lu") do
            for steps in (nothing,"0","1")
                diagnostics = withenv("BLAB_BEAT_CPU_LU_REFINEMENT_STEPS"=>steps) do
                    capture_source_diagnostics(request)
                end
                @test diagnostics["dense_solve_method"] == "lu"
                @test isempty(diagnostics["dense_solve_iterations"])
                @test isempty(diagnostics["dense_solve_relative_residuals"])
                if steps != "1"
                    @test all(!startswith(key,"dense_solve_refinement_") for key in keys(diagnostics))
                    continue
                end
                @test diagnostics["dense_solve_refinement_steps"] in 0:1
                @test diagnostics["dense_solve_refinement_operator"] == "rounded_float32"
                @test diagnostics["dense_solve_refinement_tolerance"] == 1e-10
                @test length(diagnostics["dense_solve_refinement_working_residuals"]) == 1
                returned = diagnostics["dense_solve_refinement_returned_residuals"]
                @test length(returned) == 1 && all(isfinite,returned)
                @test (diagnostics["dense_solve_refinement_status"] == "converged") ==
                    all(<=(diagnostics["dense_solve_refinement_tolerance"]),returned)
                @test diagnostics["dense_solve_refinement_working_status"] in
                    ("converged","stagnated","step_limit")
                @test occursin("Float64 residual refinement",diagnostics["message"])
            end
        end
    end
end

if basename(dirname(Base.active_project())) == "julia_metal"
    import BeatEngineCompiledMetalBundle
    const RefinementBundle = BeatEngineCompiledMetalBundle
else
    import BeatEngineCompiledCpuBundle
    const RefinementBundle = BeatEngineCompiledCpuBundle
end
@testset "compiled refinement diagnostics reach result JSON" begin
    bundle = RefinementBundle
    mktempdir() do directory
        mesh_path = joinpath(directory,"plate.msh")
        write(mesh_path,bundle.workload_plate_mesh())
        request = bundle.JSON.parse(bundle.JSON.json(bundle.representative_workload_request(mesh_path)))
        request["frequencies_hz"] = [1000.0]
        request["outputs"] = [output for output in request["outputs"] if output["id"] == "surface:p"]
        withenv("BLAB_BEAT_DENSE_SOLVE"=>"lu") do
            for steps in ("0","1")
                diagnostics = withenv("BLAB_BEAT_CPU_LU_REFINEMENT_STEPS"=>steps) do
                    mktemp() do _, output
                        redirect_stdout(output) do
                            bundle.solve_request(request;event_mode=true)
                        end
                        flush(output)
                        seekstart(output)
                        events = bundle.JSON.parse.(readlines(output))
                        only(event["result"]["diagnostics"] for event in events if event["type"] == "result")
                    end
                end
                if steps == "0"
                    @test all(!startswith(key,"dense_solve_refinement_") for key in keys(diagnostics))
                    continue
                end
                @test diagnostics["dense_solve_refinement_operator"] == "rounded_float32"
                @test diagnostics["dense_solve_refinement_steps"] in 0:1
                @test diagnostics["dense_solve_refinement_tolerance"] == 1e-10
                working = diagnostics["dense_solve_refinement_working_residuals"]
                returned = diagnostics["dense_solve_refinement_returned_residuals"]
                @test !isempty(working) && length(working) == length(returned)
                @test all(isfinite,working) && all(isfinite,returned)
                @test (diagnostics["dense_solve_refinement_status"] == "converged") ==
                    all(<=(diagnostics["dense_solve_refinement_tolerance"]),returned)
                @test diagnostics["dense_solve_refinement_working_status"] in
                    ("converged","stagnated","step_limit")
            end
        end
    end
end

function exterior_option_run(bundle, request)
    mktemp() do _, output
        redirect_stdout(output) do
            bundle.solve_request(request; event_mode=true)
        end
        flush(output)
        seekstart(output)
        events = bundle.JSON.parse.(readlines(output))
        result = last([event["result"] for event in events if event["type"] == "result"])
        values = Dict(q["id"] => q["values"] for q in result["quantities"])
        return result["diagnostics"], values
    end
end

# A closed box, normals inward: rigid walls 1, driven floor 2, open top 3.
function open_box_mesh()
    corners = [(x, y, z) for z in (0.0, 0.1) for y in (0.0, 0.1) for x in (0.0, 0.1)]
    quads = [(1, 2, 4, 3, 2), (5, 7, 8, 6, 3), (1, 5, 6, 2, 1), (3, 4, 8, 7, 1), (1, 3, 7, 5, 1), (2, 6, 8, 4, 1)]
    io = IOBuffer()
    println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n8")
    foreach(i -> println(io, i, " ", join(corners[i], " ")), 1:8)
    println(io, "\$EndNodes\n\$Elements\n12")
    for (i, (a, b, c, d, tag)) in enumerate(quads)
        println(io, 2i - 1, " 2 2 ", tag, " ", tag, " ", a, " ", b, " ", c)
        println(io, 2i, " 2 2 ", tag, " ", tag, " ", a, " ", c, " ", d)
    end
    println(io, "\$EndElements")
    return String(take!(io))
end

@testset "a CPU solve does not read the Metal solve's settings" begin
    bundle = RefinementBundle
    mktempdir() do directory
        mesh_path = joinpath(directory, "plate.msh")
        write(mesh_path, bundle.workload_plate_mesh())
        request = bundle.representative_workload_request(mesh_path)
        request["frequencies_hz"] = [1000.0]
        request["solver_options"]["bem_backend"] = "cpu"
        @test withenv(() -> exterior_option_run(bundle, request), "BLAB_BEAT_DENSE_SOLVE" => "bogus") !== nothing
    end
end

@testset "exterior formulation and boundary options reach the solve" begin
    bundle = RefinementBundle
    mktempdir() do directory
        mesh_path = joinpath(directory, "box.msh")
        write(mesh_path, open_box_mesh())
        base = bundle.JSON.parse(bundle.JSON.json(bundle.representative_workload_request(mesh_path)))
        base["frequencies_hz"] = [500.0]
        base["outputs"] = [output for output in base["outputs"] if output["id"] in ("surface:p", "sphere")]
        base["solver_options"]["symmetry"] = "off"
        boundaries = base["compiled_system"]["boundaries"]
        source = only(b for b in boundaries if b["group"]["tag"] == 2)
        filter!(b -> b["group"]["tag"] == 2, boundaries)
        for (id, tag) in (("boundary:wall", 1), ("boundary:top", 3))
            boundary = deepcopy(source)
            merge!(boundary, Dict("id" => id, "name" => id, "kind" => "rigid"))
            boundary["group"]["tag"] = tag
            push!(boundaries, boundary)
        end
        function run(options...)
            request = deepcopy(base)
            merge!(request["solver_options"], Dict{String,Any}(options...))
            return exterior_option_run(bundle, request)
        end
        plain, rigid = run()
        @test plain["formulation"] == "exterior_burton_miller_neumann"
        @test plain["absorbing_walls"] === false && plain["infinite_baffle"] === false
        for formulation in ("burton_miller", "standard", "complex_k")
            diagnostics, lined = run("formulation" => formulation, "boundary_admittance" => Dict("boundary:wall" => [0.5, 0.1]))
            @test diagnostics["formulation"] == "exterior_$(formulation)_neumann"
            @test diagnostics["absorbing_walls"] === true
            @test lined["surface:p"] != rigid["surface:p"]
            diagnostics, baffled = run("formulation" => formulation, "infinite_baffle_boundary_id" => "boundary:top")
            @test diagnostics["infinite_baffle"] === true
            @test baffled["sphere"] != rigid["sphere"]
        end
        @test run("formulation" => "complex_k", "complex_k_shift" => 0.02)[1]["complex_k_shift"] == 0.02
        @test_throws "unknown" run("boundary_admittance" => Dict("boundary:none" => 1.0))
        @test_throws "prescribed velocity" run("boundary_admittance" => Dict("boundary:source" => 1.0))
        @test_throws "complex_k formulation" run("complex_k_shift" => 0.02)
        @test_throws ErrorException run("formulation" => "chief")
        @test_throws ErrorException run("infinite_baffle_boundary_id" => "boundary:source")
    end
end

@testset "coupled formulation reaches the solve" begin
    bundle = RefinementBundle
    base = bundle.JSON.parse(bundle.JSON.json(bundle.coupled_workload_request(; tiny=true)))
    base["frequencies_hz"] = [500.0]
    function run(options...; edit=identity)
        request = deepcopy(base)
        merge!(request["solver_options"], Dict{String,Any}(options...))
        edit(request)
        return exterior_option_run(bundle, request)
    end
    plain, reference = run()
    @test plain["bem_formulation"] == "burton_miller" && plain["complex_k_shift"] === nothing
    for condensed in (true, false), formulation in ("standard", "complex_k")
        diagnostics, values = run("formulation" => formulation, "static_condensation" => condensed)
        @test diagnostics["formulation"] == (condensed ? "fem_interface_condensed" : "monolithic")
        @test diagnostics["bem_formulation"] == formulation
        @test diagnostics["complex_k_shift"] == (formulation == "complex_k" ? 0.005 : nothing)
        @test values["ui:exterior-pressure"] != reference["ui:exterior-pressure"]
    end
    shifted, values = run("formulation" => "complex_k", "complex_k_shift" => 0.05)
    @test shifted["complex_k_shift"] == 0.05
    @test values != run("formulation" => "complex_k")[2]
    @test run("formulation" => "burton_miller")[2] == reference
    # A sweep that assembles the exterior half ahead solves the same equation.
    sweep(pipeline) = withenv("BLAB_COUPLED_SWEEP_PIPELINE" => pipeline) do
        run("formulation" => "complex_k", "complex_k_shift" => 0.05; edit=function (request)
            request["frequencies_hz"] = [500.0, 550.0, 600.0, 650.0, 700.0]
        end)
    end
    (ahead, ahead_values), (_, in_turn_values) = sweep("on"), sweep("off")
    @test ahead["coupled_sweep_pipeline"] === (Threads.nthreads() > 1)
    @test ahead_values == in_turn_values
    @test_throws "complex_k formulation" run("complex_k_shift" => 0.02)
    @test_throws "must be one of" run("formulation" => "chief")
    @test_throws "CPU backend" run("formulation" => "standard", "bem_backend" => "metal")
    @test_throws "exterior system" run("formulation" => "standard", "symmetry" => "x_ground")
    # Without an exterior region there is no boundary equation to choose.
    @test_throws "requires an exterior region" run("formulation" => "standard"; edit=function (request)
        system = request["compiled_system"]
        filter!(region -> region["kind"] == "bounded_air", system["regions"])
        filter!(boundary -> boundary["region_id"] == "region:interior", system["boundaries"])
        filter!(mesh -> mesh["purpose"] == "fem_volume", system["meshes"])
        empty!(system["interfaces"])
    end)
end
end
