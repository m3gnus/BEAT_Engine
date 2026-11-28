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

"""A mesh as a Gmsh 2.2 file (physical tag 1), for the compiled requests below."""
function msh_file(mesh)
    path = tempname() * ".msh"
    open(path, "w") do io
        println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n", length(mesh.vertices))
        for (i, v) in enumerate(mesh.vertices)
            println(io, i, " ", v[1], " ", v[2], " ", v[3])
        end
        println(io, "\$EndNodes\n\$Elements\n", length(mesh.faces))
        for (i, f) in enumerate(mesh.faces)
            println(io, i, " 2 2 1 1 ", f[1], " ", f[2], " ", f[3])
        end
        println(io, "\$EndElements")
    end
    return path
end
const SLAB_MSH = msh_file(slab_mesh(n=3))
const PAIRS_MSH = msh_file(large_panel_pairs_mesh())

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
