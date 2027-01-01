# Check the fused operator against independent dense A, B, and face-to-node C.
@testset "mixed exterior Robin matrix and incident RHS" begin
    mesh = reference_sphere(0.1, 0)
    p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
    rule = triangle_rule(Float64, 4)
    k = 2pi * 1000 / 343
    mass(a,b) = assemble_l2_identity_matrix(mesh,p1,dp0,rule,a,b)
    operators = assemble_regular_galerkin_operators(mesh,p1,dp0,k,rule;
        backend=:cpu, skip_singular=false, singular_order=4)
    A,B = BeatEngineCore.burton_miller_neumann_matrices(operators,mass(:p1,:p1),mass(:p1,:dp0),k)
    C = zeros(ComplexF64, length(mesh.faces), length(mesh.vertices))
    weights = [isodd(f) ? 0.26-0.81im : 0im for f in eachindex(mesh.faces)]
    loads = [cis(0.17*f*j) for f in eachindex(mesh.faces), j in 1:2]
    for (f, nodes) in enumerate(mesh.faces), v in nodes
        C[f,v] = weights[f]
    end
    for kernel in (:scalar, :simd)
        system = assemble_burton_miller_neumann_system_cpu(mesh,p1,dp0,loads,k,rule;
            identity_p1_p1=nothing, identity_p1_dp0=nothing, robin_weights=weights,
            singular_order=4, regular_kernel=kernel, singular_kernel=kernel)
        @test isapprox(system.matrix, A - B*C)
        @test isapprox(system.rhs, B*loads)
    end
    # The scattering loads and the absorbing walls state one condition.
    for symmetry in (:off, :ground)
        raised = BoundaryMesh([v + SVector(0.0, 0.2, 0.0) for v in mesh.vertices], mesh.faces, mesh.physical_tags)
        assembled(; options...) = assemble_burton_miller_neumann_system_cpu(raised,p1,dp0,loads,k,rule;
            singular_order=4, symmetry_mode=symmetry, options...)
        identities(a) = assemble_l2_identity_matrix(raised,p1,dp0,rule,:p1,a; symmetry_mode=symmetry)
        robin = assembled(identity_p1_p1=nothing, identity_p1_dp0=nothing, robin_weights=weights)
        walls = assembled(identity_p1_p1=identities(:p1), identity_p1_dp0=identities(:dp0), wall_ratio=3 .* weights)
        @test isapprox(robin.matrix, walls.matrix)
        @test isapprox(robin.rhs, walls.rhs)
    end
    @test_throws "not both" assemble_burton_miller_neumann_system_cpu(mesh,p1,dp0,loads,k,rule;
        identity_p1_p1=nothing, identity_p1_dp0=nothing, robin_weights=weights, wall_ratio=3 .* weights)
end

@testset "identity terms face by face match the dense identities" begin
    for T in (Float32, Float64), symmetry in (:off, :x, :xy)
        sphere = reference_sphere(0.1, 0)
        # Two vertices on both planes, one on the first, so the rows weigh 1, 2 and 4.
        vertices = [SVector{3,T}(i <= 3 ? 0 : v[1], i <= 2 ? 0 : v[2], v[3]) for (i, v) in enumerate(sphere.vertices)]
        mesh = BoundaryMesh(vertices, sphere.faces, sphere.physical_tags)
        p1, dp0 = build_p1_space(mesh), build_dp0_space(mesh)
        rule = triangle_rule(T, 4)
        weights = BeatEngineCore.p1_symmetry_orbit_weights(mesh, symmetry)
        @test Set(weights) == Set{T}(symmetry == :off ? (1,) : symmetry == :x ? (1, 2) : (1, 2, 4))
        dense(a) = assemble_l2_identity_matrix(mesh, p1, dp0, rule, :p1, a; symmetry_mode=symmetry)
        count = length(mesh.faces)
        drives = Complex{T}[cis(0.17 * f * j) for f in 1:count, j in 1:2]
        ratio = Complex{T}[f % 3 == 1 ? 0.26 - 0.81im : 0im for f in 1:count]
        aperture = findall(f -> f % 3 == 2, 1:count)
        # Nothing drives an aperture element, nor here an absorbing one.
        still = [f % 3 == 0 ? drives[f, j] : zero(Complex{T}) for f in 1:count, j in 1:2]
        panels = BeatEngineCore.BeatCpuPanelSources(still, dp0, ratio, aperture)
        for sources in (drives, panels), coefficient in (Complex{T}(0.3, -0.7), zero(Complex{T}))
            nodes = length(vertices)
            lhs, rhs = zeros(Complex{T}, nodes, nodes), zeros(Complex{T}, nodes, size(sources, 2))
            expected_lhs, expected_rhs = Complex{T}.(dense(:p1)) ./ 2, zero(rhs)
            BeatEngineCore._beat_cpu_add_identity_sources!(
                expected_lhs, expected_rhs, sources, dense(:dp0), coefficient, p1, dp0)
            BeatEngineCore._beat_cpu_add_face_identities!(
                lhs, rhs, sources, mesh, rule, weights, coefficient, p1, dp0)
            @test isapprox(lhs, expected_lhs)
            @test isapprox(rhs, expected_rhs)
        end
    end
end
