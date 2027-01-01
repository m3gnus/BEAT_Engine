# Standalone, and safe to include in runtests.jl via an isolated driver namespace.
# The static near correction through the compiled driver: the request keys,
# both CPU exterior assemblies agreeing with it on, the diagnostics, and the
# refusals (CUDA, ROCm, interior FEM, a tensor-scheme request).
module CompiledNearCorrectionTests
using Test, StaticArrays, LinearAlgebra, Base64, JSON
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))

function captured_result(request)
    mktemp() do _, io
        redirect_stdout(io) do
            solve_request(request; event_mode=true)
        end
        flush(io); seekstart(io)
        only([JSON.parse(line)["result"] for line in eachline(io)])
    end
end

const V3 = SVector{3,Float64}
include(joinpath(@__DIR__, "near_correction_static_helpers.jl"))

"""The meshes as Gmsh 2.2 files (physical tag 1), for the compiled requests below."""
const SLAB_MSH = slab_msh_file(slab_mesh(n=3))
const PAIRS_MSH = slab_msh_file(large_panel_pairs_mesh())

"""The example request on a mesh: the thin slab (P holds tier 1 and band pairs), the
short-reach pairs on large panels (`large_panel_pairs_mesh`), or the two tetrahedra of
test_meshes (P is empty: the zero-selection case, Q8)."""
function near_request(; enabled=true, assembly="direct_system", precision="float64", mesh=:slab)
    request = JSON.parsefile(joinpath(@__DIR__, "..", "..", "beat_contract", "example-exterior-request.json"))
    request["compiled_system"]["meshes"][1]["file"] = mesh == :slab ? SLAB_MSH : mesh == :pairs ? PAIRS_MSH :
        joinpath(@__DIR__, "..", "test_meshes", "two_tetrahedra.msh")
    request["compiled_system"]["meshes"][1]["scale_to_m"] = mesh == :tetrahedra ? 0.1 : 1.0
    request["compiled_system"]["boundaries"][1]["group"]["tag"] = 1
    request["frequencies_hz"] = [300.0]
    request["solver_options"]["quadrature_order"] = 2
    request["solver_options"]["singular_order"] = 4
    request["solver_options"]["precision"] = precision
    request["solver_options"]["burton_miller_assembly"] = assembly
    request["solver_options"]["near_correction_enabled"] = enabled
    enabled && (request["solver_options"]["near_correction_scheme"] = "static")
    request["outputs"] = [Dict("id" => q, "quantity" => q, "target_ids" => [], "options" => Dict())
        for q in ("bem_boundary_pressure", "radiation_impedance")]
    return request
end

decoded(result, id) = begin
    item = only(filter(q -> q["id"] == id, result["quantities"]))
    reinterpret(ComplexF64, base64decode(item["values"]["content_base64"]))
end

message(f) = try
    f(); ""
catch error
    sprint(showerror, error)
end

@testset "compiled static near correction: keys, routes and diagnostics" begin
    off = captured_result(near_request(enabled=false))
    absent = near_request(enabled=false)
    delete!(absent["solver_options"], "near_correction_enabled")
    @test captured_result(absent)["quantities"] == off["quantities"]
    @test !haskey(off["diagnostics"], "near_correction")
    direct = captured_result(near_request())
    operators = captured_result(near_request(assembly="operator_matrices"))
    near = direct["diagnostics"]["near_correction"]
    @test near["scheme"] == "static"
    @test near["separation"] == 0.5 && near["singular_closeness"] == 0.3
    @test near["tier1_separation"] == 0.1 && near["tier1_closeness"] == 0.15
    @test near["pairs"]["total"] > 0
    @test near["k_max"] ≈ 2pi * 300 / 343 rtol = 1e-6
    # The fused system and the four operators agree with the correction on, and it moves the answer.
    p_direct, p_operators, p_off = (decoded(r, "bem_boundary_pressure") for r in (direct, operators, off))
    @test norm(p_direct - p_operators) / norm(p_operators) < 1e-12
    @test norm(p_direct - p_off) / norm(p_off) > 1e-8
    # Zero pairs selected (Q8): bit-identical to the correction off.
    q8 = captured_result(near_request(mesh=:tetrahedra))
    @test q8["diagnostics"]["near_correction"]["pairs"]["total"] == 0
    @test q8["quantities"] == captured_result(near_request(enabled=false, mesh=:tetrahedra))["quantities"]
    # Thresholds pass through, and the tier 1 split follows a smaller band.
    narrow = near_request()
    narrow["solver_options"]["near_correction_separation"] = 0.05
    @test captured_result(narrow)["diagnostics"]["near_correction"]["tier1_separation"] == 0.05
end

@testset "compiled static near correction with large panels: both run" begin
    # k h = 8 on the large faces: the panel rules correct every pair outside P, and P stays
    # the near correction's (near_correction_routes_tests.jl checks the operators).
    large = Dict("frequencies_hz" => [8 / 0.05 * 343 / 2pi])
    mesh, k = large_panel_pairs_mesh(), 8 / 0.05
    panels = BeatEngineCore.large_panel_plan(BeatEngineCore.LargePanelRules(mesh, 4), k)
    plan = BeatEngineCore.build_near_correction_static_plan(mesh, :off; k_max=k)
    @test any(pair -> BeatEngineCore._large_panel_pair_is_large(panels, pair), plan.moments.selection.pairs)
    request(; kwargs...) = merge(near_request(; mesh=:pairs, kwargs...), large)
    direct = captured_result(request())
    operators = captured_result(request(assembly="operator_matrices"))
    off = captured_result(request(enabled=false))
    for result in (direct, operators, off)
        @test result["diagnostics"]["large_panel_correction"] == "applied"
        @test result["diagnostics"]["large_panel_count"] > 0
    end
    @test direct["diagnostics"]["near_correction"]["pairs"]["total"] > 0
    p_direct, p_operators, p_off = (decoded(r, "bem_boundary_pressure") for r in (direct, operators, off))
    @test norm(p_direct - p_operators) / norm(p_operators) < 1e-10
    @test norm(p_direct - p_off) / norm(p_off) > 1e-6
end

@testset "compiled static near correction: every formulation" begin
    solve(formulation, enabled; options...) = begin
        request = near_request(; enabled)
        request["solver_options"]["formulation"] = formulation
        merge!(request["solver_options"], Dict(String(key) => value for (key, value) in options))
        captured_result(request)
    end
    pressure(result) = decoded(result, "bem_boundary_pressure")
    change(a, b) = norm(a - b) / norm(b)
    on = Dict(name => solve(name, true) for name in ("burton_miller", "standard", "complex_k"))
    for (name, result) in on
        @test result["diagnostics"]["formulation"] == "exterior_$(name)_neumann"
        @test result["diagnostics"]["near_correction"]["pairs"]["total"] > 0
        @test change(pressure(result), pressure(solve(name, false))) > 1e-8
    end
    # Less damping leads to the standard equation; the moments cover the damped wavenumber.
    barely = pressure(solve("complex_k", true; complex_k_shift=1e-7))
    @test change(barely, pressure(on["standard"])) < change(pressure(on["complex_k"]), pressure(on["standard"])) / 100
    heavy = solve("complex_k", true; complex_k_shift=0.5)
    @test heavy["diagnostics"]["near_correction"]["k_max"] ≈ 2pi * 300 / 343 * hypot(1, 0.5) rtol = 1e-6
    single = near_request(precision="float32")
    single["solver_options"]["formulation"] = "complex_k"
    item = only(filter(q -> q["id"] == "bem_boundary_pressure", captured_result(single)["quantities"]))
    values = reinterpret(ComplexF32, base64decode(item["values"]["content_base64"]))
    @test change(values, pressure(on["complex_k"])) < 1e-3
end

@testset "compiled static near correction: scattering" begin
    function scattered(frequencies, symmetry; file=SLAB_MSH, options...)
        request = JSON.parsefile(joinpath(@__DIR__, "..", "..", "beat_contract", "example-scattering-request.json"))
        mesh = request["compiled_system"]["meshes"][1]
        merge!(mesh, Dict("file" => file, "scale_to_m" => 1.0, "translation_m" => [0.0, 0.3, 0.0]))
        request["compiled_system"]["boundaries"][1]["group"]["tag"] = 1
        request["frequencies_hz"] = frequencies
        merge!(request["solver_options"], Dict("quadrature_order" => 2, "singular_order" => 4,
            "precision" => "float64", "symmetry" => symmetry), Dict(String(k) => v for (k, v) in options))
        mktemp() do _, io
            redirect_stdout(() -> solve_request(request; event_mode=true), io)
            flush(io); seekstart(io)
            map(line["result"] for line in JSON.parse.(eachline(io)) if haskey(line, "result")) do result
                item = first(q for q in result["quantities"] if q["quantity"] == "exterior_scattered_pressure")
                precision = item["values"]["dtype"] == "complex64" ? ComplexF32 : ComplexF64
                result["diagnostics"], collect(reinterpret(precision, base64decode(item["values"]["content_base64"])))
            end
        end
    end
    change(a, b) = norm(a - b) / norm(b)
    # Panels near the slab's thickness, which the ordinary rules resolve. On the coarse
    # slab even order 12 does not: it stays as wrong as order 2.
    refined = slab_msh_file(slab_mesh(n=12))
    for symmetry in ("off", "ground")
        frequencies = [300.0, 8000.0]
        (low, low_values), (high, high_values) = scattered(frequencies, symmetry; near_correction_enabled=true, near_correction_above_band="skip")
        @test low["near_correction"]["applied"] && !high["near_correction"]["applied"]
        (_, off_low), (_, off_high) = scattered(frequencies, symmetry)
        _, strict = only(scattered([300.0], symmetry; near_correction_enabled=true))
        _, fine = only(scattered([300.0], symmetry; file=refined, quadrature_order=10, singular_order=8))
        @test change(low_values, strict) < 1e-6 && high_values == off_high
        @test change(low_values, fine) < 0.1 && change(off_low, fine) > 0.5
    end
end

@testset "compiled static near correction: skip mode" begin
    requested(frequencies, formulation="standard"; enabled=true, skip=true, options...) = begin
        request = near_request(; enabled)
        request["solver_options"]["formulation"] = formulation
        skip && (request["solver_options"]["near_correction_above_band"] = "skip")
        merge!(request["solver_options"], Dict(String(key) => value for (key, value) in options))
        request["frequencies_hz"] = frequencies
        request
    end
    run(request) = mktemp() do _, io
        redirect_stdout(() -> solve_request(request; event_mode=true), io)
        flush(io); seekstart(io)
        results = [line["result"] for line in JSON.parse.(eachline(io)) if haskey(line, "result")]
        @test [result["freq_hz"] for result in results] == request["frequencies_hz"]
        results
    end
    solve(args...; options...) = run(requested(args...; options...))
    pressure(result) = decoded(result, "bem_boundary_pressure")
    applied(result) = result["diagnostics"]["near_correction"]["applied"]
    # 8 kHz is beyond the moments' band on this mesh: refused by default, see below.
    SKIP_BAND_PLAN[] = nothing
    low, high = solve([300.0, 8000.0])
    kept = SKIP_BAND_PLAN[].plan
    reach = maximum(kept.moments.reach)
    @test kept.moments.k_max ≈ min(12 / reach, max(4 / reach, 37.0)) rtol = 1e-6
    @test applied(low) && !applied(high)
    # The next batch shares the plan, whatever its frequencies or formulation, and repeats its numbers.
    @test pressure(only(solve([300.0]))) == pressure(low)
    @test applied(only(solve([500.0], "complex_k")))
    @test !applied(only(solve([8000.0])))
    @test SKIP_BAND_PLAN[].plan === kept
    # Another precision, symmetry, threshold or mesh never does, even with equal coordinates.
    for change in ((precision="float32",), (symmetry="ground", ground_plane_min_clearance_m=0.0), (near_correction_separation=0.4,))
        request = requested([300.0]; change...)
        haskey(change, :symmetry) && (request["compiled_system"]["meshes"][1]["translation_m"] = [0.0, 0.01, 0.0])
        before = SKIP_BAND_PLAN[].plan
        @test applied(only(run(request)))
        @test SKIP_BAND_PLAN[].plan !== before
    end
    other = requested([300.0]); other["compiled_system"]["meshes"][1]["scale_to_m"] = 0.5
    run(other)
    @test SKIP_BAND_PLAN[].plan !== kept
    # A solve without skip mode frees it, and agrees.
    strict = only(solve([300.0]; skip=false))
    @test SKIP_BAND_PLAN[] === nothing
    @test !haskey(strict["diagnostics"]["near_correction"], "applied")
    @test norm(pressure(low) - pressure(strict)) < 1e-6 * norm(pressure(strict))
    off_low, off_high = solve([300.0, 8000.0]; enabled=false, skip=false)
    @test norm(pressure(low) - pressure(off_low)) > 1e-3 * norm(pressure(low))
    @test pressure(high) == pressure(off_high)
    # A request wholly above the band prepares nothing.
    above = only(solve([8000.0]))
    @test SKIP_BAND_PLAN[] === nothing && !applied(above) && pressure(above) == pressure(off_high)
    direct = solve([300.0, 8000.0], "burton_miller")
    separate = solve([300.0, 8000.0], "burton_miller"; burton_miller_assembly="operator_matrices")
    @test all(norm(pressure(a) - pressure(b)) < 1e-10 * norm(pressure(b)) for (a, b) in zip(direct, separate))
    bad = requested([300.0]; near_correction_above_band="ignore")
    @test occursin("\"refuse\" or \"skip\"", message(() -> solve_request(bad)))
    # One large panel does not end the correction before 2 kHz where the moments reach that far.
    coarse, fine = (slab_mesh(n=1, L=size, g=0.005) for size in (0.15, 0.04))
    limit(mesh) = BeatEngineCore.near_correction_static_skip_k(mesh, :off; separation=0.5, singular_closeness=0.3,
        tier1_separation=0.1, tier1_closeness=0.15)
    @test limit(coarse) == 37
    @test limit(fine) > 60
    SKIP_BAND_PLAN[] = nothing
end

@testset "compiled static near correction: readiness" begin
    # A worker that has not loaded Metal advertises the scheme on CPU only, so negotiation refuses a
    # Metal request with the correction on instead of the solve failing (Metal: metal_compiled_*).
    schemes = worker_ready_announcement()["near_correction_schemes"]
    @test schemes["cpu"] == ["static"]
    @test schemes["metal"] == (BeatEngineCore.METAL_MODULE === nothing ? [] : ["static"])
    withenv("BLAB_METAL_REGULAR_KERNEL_MODE" => "not_a_mode") do
        bad = worker_ready_announcement()["near_correction_schemes"]
        @test bad["cpu"] == ["static"] && bad["metal"] == []
    end
end

@testset "compiled static near correction: refusals" begin
    for backend in ("cuda", "rocm")
        request = near_request(precision="float32")
        request["solver_options"]["bem_backend"] = backend
        @test occursin("BEAT CPU and BEAT Metal only", message(() -> solve_request(request)))
    end
    # Beyond the moment cache's real band (k * reach > 12 on the slab's band pairs): refused, naming the remedies.
    beyond = near_request()
    beyond["frequencies_hz"] = [8000.0]
    text = message(() -> solve_request(beyond))
    @test occursin("k * reach", text) && occursin("near_correction_separation", text) &&
        occursin("near_correction_enabled = false", text)
    tensor = near_request()
    tensor["solver_options"]["near_correction_scheme"] = "tensor"
    @test occursin("near_correction_scheme", message(() -> solve_request(tensor)))
    interior = near_request()
    interior["compiled_system"]["regions"][1]["kind"] = "bounded_air"
    @test occursin("interior FEM solve has none", message(() -> solve_request(interior)))
    cold = near_request()
    cold["frequencies_hz"] = Float64[]
    @test !isempty(message(() -> solve_request(cold)))
end

end
