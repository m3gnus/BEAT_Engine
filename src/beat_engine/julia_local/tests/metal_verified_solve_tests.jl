# Run on Metal hardware under julia_metal (scripts/qualify_accelerator.py); unavailable hardware
# must not certify this gate. The opt-in verified Metal solve through the worker's own entry point.
# The dense solve itself is tested without a GPU in verified_solve_tests.jl.
using Test, JSON, Base64, LinearAlgebra
import Metal
using BeatEngineCompiledMetalBundle
const Bundle = BeatEngineCompiledMetalBundle

@test Metal.functional()

"""Solve through `solve_request`; the events, in order, and the exception that ended it, if any."""
function run_request(request)
    mktemp() do _, io
        failure = redirect_stdout(io) do
            try
                Bundle.solve_request(JSON.parse(JSON.json(request)); event_mode=true)
                nothing
            catch exception
                exception
            end
        end
        flush(io)
        seekstart(io)
        events = [JSON.parse(line) for line in eachline(io) if !isempty(line)]
        return [event["result"] for event in events if get(event, "type", nothing) == "result"], failure
    end
end

function solve(request)
    results, failure = run_request(request)
    failure === nothing || throw(failure)
    return results
end

"""Every output quantity of a result, by id."""
function values(result)
    return Dict(map(result["quantities"]) do quantity
        v = quantity["values"]
        type = Dict("complex64" => ComplexF32, "complex128" => ComplexF64)[v["dtype"]]
        quantity["id"] => ComplexF64.(reinterpret(type, base64decode(v["content_base64"])))
    end)
end

"""The largest relative difference of any one quantity, so that no quantity hides behind a larger one."""
function relative(a, b)
    keys(a) == keys(b) && !isempty(a) || error("The results have different outputs.")
    return maximum(norm(a[id] - b[id]) / norm(b[id]) for id in keys(b))
end

const FREQUENCIES = [400.0, 900.0, 2000.0, 1300.0]

"""The workload's quarter plate (symmetry xy) or the octahedron driver (off, x, xy)."""
function plate_request(directory; verified=true, options...)
    path = joinpath(directory, "plate.msh")
    write(path, Bundle.workload_plate_mesh())
    request = Bundle.representative_workload_request(path)
    request["frequencies_hz"] = FREQUENCIES
    merge!(request["solver_options"], Dict("bem_backend" => "metal"), Dict(String(k) => v for (k, v) in options))
    verified && (request["solver_options"]["metal_verified_solve"] = true)
    return request
end

mktempdir() do directory
    @testset "verified results are complete, ordered and close to stock" begin
        stock = solve(plate_request(directory; verified=false))
        reference = solve(plate_request(directory; verified=false, bem_backend="cpu", precision="float64"))
        sequential = withenv(() -> solve(plate_request(directory)), "BLAB_METAL_PIPELINE" => "0")
        pipelined = withenv(() -> solve(plate_request(directory)), "BLAB_METAL_PIPELINE" => "1")
        @test [r["freq_hz"] for r in sequential] == FREQUENCIES
        @test [r["freq_hz"] for r in pipelined] == FREQUENCIES
        @test all(r -> r["diagnostics"]["metal_pipeline"] === false, sequential)
        @test all(r -> r["diagnostics"]["metal_pipeline"] === true, pipelined)
        for (a, b, s, r) in zip(sequential, pipelined, stock, reference)
            @test all(quantity -> all(isfinite, quantity), Base.values(values(a)))
            @test values(a) == values(b)
            @test relative(values(a), values(s)) < 1e-5
            @test relative(values(a), values(r)) < 1e-3
            checked = a["diagnostics"]["metal_verified_solve"]
            @test checked["limit"] == 1e-5
            @test length(checked["returned_relative_residuals"]) == 1
            @test !haskey(checked, "combined_relative_residuals")
            @test a["diagnostics"]["dense_solve_method"] == "lu"
            @test !haskey(s["diagnostics"], "metal_verified_solve")
        end
    end

    @testset "each result says which kernels assembled it" begin
        kernels(results) = [r["diagnostics"]["metal_regular_kernel"] for r in results]
        request = plate_request(directory)
        tiles = solve(request)
        @test all(==("reciprocal_tiles"), kernels(tiles))
        guard_only = withenv(() -> solve(request), "BLAB_METAL_RECIPROCAL_TILES" => "off")
        @test all(==("packed_fused"), kernels(guard_only))
        for (a, b) in zip(tiles, guard_only)
            @test relative(values(a), values(b)) < 1e-5
        end
        # The plate's 40 mm panels (57 mm long edge) pass k h = 4 near 3.9 kHz and 6 near 5.8 kHz.
        request["frequencies_hz"] = [1000.0, 5000.0, 9000.0]
        for (limit, expected) in (
            ("4", ["none", "gpu", "gpu"]),
            ("6", ["none", "none", "gpu"]),
            (nothing, ["none", "gpu", "gpu"]),
        )
            withenv("BLAB_BEAT_LARGE_PANEL_KH" => limit) do
                touching(results) = [r["diagnostics"]["metal_large_panel_touching"] for r in results]
                gpu = solve(request)
                @test all(==("reciprocal_tiles"), kernels(gpu))
                @test touching(gpu) == expected
                host = withenv(() -> solve(request), "BLAB_METAL_LARGE_PANEL_TOUCHING" => "cpu")
                @test touching(host) == replace(expected, "gpu" => "cpu")
                for (a, b) in zip(gpu, host)
                    @test relative(values(a), values(b)) < 1e-4
                end
                stock = withenv(() -> solve(request), "BLAB_METAL_RECIPROCAL_TILES" => "off")
                @test all(==("packed_fused"), kernels(stock))
                for (a, b) in zip(gpu, stock)
                    @test relative(values(a), values(b)) < 1e-5
                end
            end
        end
    end

    @testset "a request's own large-panel limit wins over the verified default" begin
        touching(results) = [r["diagnostics"]["metal_large_panel_touching"] for r in results]
        function at(limit)
            request = plate_request(directory; large_panel_kh_limit=limit)
            request["frequencies_hz"] = [1000.0, 5000.0, 9000.0]
            return solve(request)
        end
        for method in ("lu", "gmres")
            withenv("BLAB_BEAT_LARGE_PANEL_KH" => nothing, "BLAB_BEAT_DENSE_SOLVE" => method) do
                for (limit, expected) in (6 => ["none", "none", "gpu"], 4 => ["none", "gpu", "gpu"],
                                          0 => ["none", "none", "none"], nothing => ["none", "gpu", "gpu"])
                    results = at(limit)
                    @test touching(results) == expected
                    @test all(r -> r["diagnostics"]["dense_solve_method"] == method, results)
                end
            end
        end
        @test withenv(() -> touching(at(6)), "BLAB_BEAT_LARGE_PANEL_KH" => "4") == ["none", "gpu", "gpu"]
    end

    @testset "near correction is applied at every frequency" begin
        path = joinpath(directory, "slab.msh")
        write(path, Bundle.workload_thin_slab_mesh())
        request = Bundle.workload_request(path, "off")
        request["frequencies_hz"] = [1000.0, 2000.0]
        merge!(request["solver_options"], Bundle.near_correction_workload_options(), Dict("bem_backend" => "metal"))
        stock = solve(request)
        request["solver_options"]["metal_verified_solve"] = true
        for pipeline in ("0", "1")
            verified = withenv(() -> solve(request), "BLAB_METAL_PIPELINE" => pipeline)
            for (a, s) in zip(verified, stock)
                @test a["diagnostics"]["metal_regular_kernel"] == "packed_fused"
                @test relative(values(a), values(s)) < 1e-5
            end
        end
    end

    @testset "GMRES agrees with the LU and hands over to it" begin
        driver = joinpath(directory, "driver-gmres.msh")
        write(driver, Bundle.workload_transducer_mesh("x"))
        network = Bundle.transducer_workload_request(driver, "x"; precision="float32")
        merge!(network["solver_options"], Dict("bem_backend" => "metal", "metal_verified_solve" => true))
        for request in (plate_request(directory), network), pipeline in ("0", "1")
            run(settings...) = withenv(() -> solve(request), "BLAB_METAL_PIPELINE" => pipeline, settings...)
            direct = run("BLAB_BEAT_DENSE_SOLVE" => "lu")
            krylov = run("BLAB_BEAT_DENSE_SOLVE" => "gmres")
            stalled = run("BLAB_BEAT_DENSE_SOLVE" => "gmres", "BLAB_BEAT_GMRES_MAX_ITERATIONS" => "1")
            for (index, (a, b, c)) in enumerate(zip(krylov, direct, stalled))
                diagnostics = a["diagnostics"]
                @test diagnostics["dense_solve_method"] == "gmres" && diagnostics["factorization_count"] == 0
                @test all(<(1e-5), diagnostics["metal_verified_solve"]["returned_relative_residuals"])
                @test all(diagnostics["dense_solve_warm_start_used"]) == (index > 1)
                @test relative(values(a), values(b)) < 1e-5
                @test b["diagnostics"]["dense_solve_method"] == "lu"
                @test relative(values(c), values(b)) < 1e-5
            end
            # The evenly driven octahedron converges in one iteration, so only the plate can stall, and
            # only at the first frequency: later ones may need no more than their starting guess.
            request === network && continue
            first_stalled = first(stalled)["diagnostics"]
            @test first_stalled["dense_solve_method"] == "lu" && first_stalled["dense_solve_fell_back"]
            @test first_stalled["dense_solve_fallback_reason"] == "iteration_limit"
            @test values(first(stalled)) == values(first(direct))
        end
    end

    @testset "a frequency that misses the limit ends the request" begin
        # Below the rounding of the Float64 product itself, so every frequency misses.
        for pipeline in ("0", "1")
            results, failure = withenv(() -> run_request(plate_request(directory)),
                "BLAB_METAL_RESIDUAL_LIMIT" => "1e-17", "BLAB_METAL_PIPELINE" => pipeline)
            @test isempty(results)
            @test failure isa Bundle.BeatEngineCore.BeatVerifiedSolveError
            @test occursin("400.0 Hz", sprint(showerror, failure))
        end
        # The next request on the same worker is unaffected.
        @test length(solve(plate_request(directory))) == length(FREQUENCIES)
    end

    @testset "a pressure refined in Float64 reaches every output" begin
        # Below what a Float32 pressure can reach, so every frequency needs the Float64 steps.
        driver = joinpath(directory, "driver.msh")
        write(driver, Bundle.workload_transducer_mesh("x"))
        network = Bundle.transducer_workload_request(driver, "x"; precision="float32")
        merge!(network["solver_options"], Dict("bem_backend" => "metal", "metal_verified_solve" => true))
        for request in (plate_request(directory), network), pipeline in ("0", "1")
            withenv("BLAB_METAL_PIPELINE" => pipeline) do
                ordinary = solve(request)
                refined = withenv(() -> solve(request), "BLAB_METAL_RESIDUAL_LIMIT" => "1e-10")
                for (a, o) in zip(refined, ordinary)
                    checked = a["diagnostics"]["metal_verified_solve"]
                    @test relative(values(a), values(o)) < 1e-5
                    @test checked["float64_steps"] >= 1
                    @test all(<(1e-10), checked["returned_relative_residuals"])
                    @test any(>(1e-10), checked["float32_copy_relative_residuals"])
                    @test !haskey(o["diagnostics"]["metal_verified_solve"], "float64_steps")
                    request === network && @test all(<(1e-10), checked["combined_relative_residuals"])
                end
            end
        end
    end

    @testset "an output that is not finite ends the request" begin
        request = plate_request(directory; verified=false)
        push!(request["outputs"], Dict("id" => "far", "quantity" => "exterior_pressure", "target_ids" => [],
            "options" => Dict("points_m" => [[0.0, 0.0, 1e30]])))
        # The squared distance overflows Float32. Without the option the value is returned as it is.
        @test !all(isfinite, values(first(solve(request)))["far"])
        request["solver_options"]["metal_verified_solve"] = true
        results, failure = run_request(request)
        @test isempty(results)
        text = sprint(showerror, failure)
        @test failure isa Bundle.BeatEngineCore.BeatVerifiedSolveError
        @test occursin("400.0 Hz", text) && occursin("exterior_pressure (output \"far\")", text)
        for quantity in ("exterior_pressure", "bem_boundary_pressure", "bem_boundary_neumann", "radiation_impedance",
                         "radiation_impedance_matrix", "diaphragm_velocity", "voice_coil_current"), bad in (NaN, Inf)
            output = Dict("id" => "out", "quantity" => quantity)
            broken = ComplexF32[1 bad; 0 1]
            @test_throws "$quantity (output \"out\") contains NaN" Bundle.checked_quantity_wire(5.0, output, broken, "u", ["a", "b"])
            @test Bundle.checked_quantity_wire(nothing, output, broken, "u", ["a", "b"])["quantity"] == quantity
        end
    end

    @testset "refused combinations" begin
        for (options, message) in (
            ((; bem_backend="cpu"), "metal_verified_solve needs"),
            ((; precision="float64"), "metal_verified_solve needs"),
            ((; burton_miller_assembly="operator_matrices"), "metal_verified_solve needs"),
            ((; metal_verified_solve="yes"), "must be true or false"),
        )
            results, failure = run_request(plate_request(directory; verified=false, metal_verified_solve=true, options...))
            @test isempty(results) && occursin(message, sprint(showerror, failure))
        end
        # Wrong settings, also where no frequency would use them: this request has no large panels.
        for (name, value) in ("BLAB_METAL_RESIDUAL_LIMIT" => "1e-3", "BLAB_METAL_RECIPROCAL_TILES" => "yes",
                              "BLAB_METAL_LARGE_PANEL_TOUCHING" => "gpu")
            results, failure = withenv(() -> run_request(plate_request(directory)), name => value)
            @test isempty(results) && occursin(name, sprint(showerror, failure))
            # An ordinary solve does not read them.
            @test length(withenv(() -> solve(plate_request(directory; verified=false)), name => value)) == length(FREQUENCIES)
        end
    end

    @testset "driver networks use the same checked columns" begin
        for symmetry in ("off", "x", "xy")
            path = joinpath(directory, "driver-$symmetry.msh")
            write(path, Bundle.workload_transducer_mesh(symmetry))
            request = Bundle.transducer_workload_request(path, symmetry; precision="float32")
            request["solver_options"]["bem_backend"] = "metal"
            stock = solve(request)
            request["solver_options"]["metal_verified_solve"] = true
            for (a, s) in zip(solve(request), stock)
                @test relative(values(a), values(s)) < 1e-5
                # One driver: scaling its column by its velocity leaves the relative residual as it was.
                checked = a["diagnostics"]["metal_verified_solve"]
                @test checked["combined_relative_residuals"] ≈ checked["returned_relative_residuals"] rtol = 1e-9
            end
        end
    end
end
