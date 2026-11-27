# Run standalone or from runtests.jl. The static near-correction scheme: the
# two-tier pair selection, the exact inner integrals, the moments against the
# golden pair vectors and against BEAT's own pair kernel, and the cache.
if !isdefined(@__MODULE__, :BeatEngineCore)
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
end

module NearCorrectionStaticTests
using Test, LinearAlgebra, StaticArrays, JSON, SHA
using ..BeatEngineCore
const B = BeatEngineCore
const V3 = SVector{3,Float64}

face_normal(t) = normalize(cross(t[2] - t[1], t[3] - t[1]))
relative(a, b) = norm(a .- b) / max(norm(b), floatmin(Float64))

"""A thin slab L x L x g: two n x n grids joined by side strips g wide.

The two large faces sit g apart (s = g / diameter for facing pairs) and the
side strips are slivers when g is far below L / n: the thin-wall geometry the
static scheme exists for. `origin` shifts it; `open_x0` and `open_y0` leave
out the strips on x = 0 and y = 0, so the slab is a legal half or quarter
domain whose open edges touch the symmetry planes.
"""
function slab_mesh(; L=0.2, g=0.005, n=4, origin=V3(0.0, 0.0, 0.0), open_x0=false, open_y0=false)
    vertices = V3[]
    index = Dict{NTuple{3,Int},Int}()
    point(i, j, k) = get!(index, (i, j, k)) do
        push!(vertices, origin + V3(L * i / n, L * j / n, g * k))
        length(vertices)
    end
    faces = NTuple{3,Int}[]
    quad!(a, b, c, d) = (push!(faces, (a, b, c)); push!(faces, (a, c, d)))
    for i in 0:(n - 1), j in 0:(n - 1)
        quad!(point(i, j, 1), point(i + 1, j, 1), point(i + 1, j + 1, 1), point(i, j + 1, 1))  # top, +z
        quad!(point(i, j, 0), point(i, j + 1, 0), point(i + 1, j + 1, 0), point(i + 1, j, 0))  # bottom, -z
    end
    for i in 0:(n - 1)
        open_y0 || quad!(point(i, 0, 0), point(i + 1, 0, 0), point(i + 1, 0, 1), point(i, 0, 1)) # y = 0
        quad!(point(i, n, 0), point(i, n, 1), point(i + 1, n, 1), point(i + 1, n, 0))          # y = L
        open_x0 || quad!(point(0, i, 0), point(0, i, 1), point(0, i + 1, 1), point(0, i + 1, 0)) # x = 0
        quad!(point(n, i, 0), point(n, i + 1, 0), point(n, i + 1, 1), point(n, i, 1))          # x = L
    end
    return BoundaryMesh(vertices, faces, fill(1, length(faces)))
end

"""BEAT's pair kernel on a rule: the reference the contraction must reproduce."""
function kernel_blocks(test, trial, nx, ny, k, test_points, trial_points, weights)
    S = zeros(ComplexF64, 3, 1); D = zeros(ComplexF64, 3, 3); K = zeros(ComplexF64, 3, 1); H = zeros(ComplexF64, 3, 3)
    cx = B.surface_curls(test, nx); cy = B.surface_curls(trial, ny)
    jac = norm(cross(test[2] - test[1], test[3] - test[1])) * norm(cross(trial[2] - trial[1], trial[3] - trial[1]))
    B._beat_cpu_accumulate_pair!(S, D, K, H, (1, 2, 3), (1, 2, 3), 1, test, trial, nx, ny, cx, cy, dot(nx, ny), jac, k,
        test_points, trial_points, weights)
    return (single_layer=vec(S), double_layer=D, adjoint_double_layer=vec(K), hypersingular=H)
end

"""A one-pair moment cache built from geometry, for contraction checks."""
function pair_cache(test, trial, nx, ny, kind, orientation, tier, order, k_max; terms=nothing, cx=nothing, cy=nothing)
    reach = maximum(norm(a - b) for a in test, b in trial)
    count = terms === nothing ? B.near_correction_static_term_count(k_max * reach) : terms
    moments = B.near_correction_static_pair_moments(test, trial, nx, ny, kind, orientation, tier, order, count)
    cx = cx === nothing ? B.surface_curls(test, nx) : cx
    cy = cy === nothing ? B.surface_curls(trial, ny) : cy
    selection = B.NearCorrectionStaticSelection(B.SymmetryTransform[], B.NearCorrectionStaticPair[], 0.5, 0.3, 0.1, 0.15, 0.25)
    return B.NearCorrectionStaticMoments(selection, [count], [0], moments, [reach],
        [SMatrix{3,3,Float64,9}((dot(cx[i], cy[j]) for i in 1:3, j in 1:3)...)], [dot(nx, ny)],
        Float64(k_max), 0.0, 0.0, 0.0, 0, 0, 0)
end

bm_blocks(b, k) = (-b.double_layer .+ B.burton_miller_coupling(abs(k)) .* b.hypersingular,
                   b.single_layer .+ B.burton_miller_coupling(abs(k)) .* b.adjoint_double_layer)

@testset "static near correction: quadrature and inner integrals" begin
    rule = B._NEAR_STATIC_KRONROD
    for degree in 0:22
        @test abs(sum(rule.kronrod .* rule.nodes .^ degree) - 1 / (degree + 1)) < 1e-14
    end
    for degree in 0:13
        @test abs(sum(rule.gauss .* rule.nodes .^ degree) - 1 / (degree + 1)) < 1e-14
    end

    # Brute force: the triangle split four ways five times, tensor 10 per leaf.
    triangle = (V3(0, 0, 0), V3(1.0, 0.1, 0), V3(0.2, 0.9, 0.05))
    normal = face_normal(triangle)
    leaf_rule = B.tensor_triangle_rule(Float64, 10)
    function brute(x, q)
        d = dot(x - triangle[1], normal)
        rho0 = x - d * normal
        I = 0.0
        V = zero(V3)
        function visit(t, level)
            if level == 0
                area2 = norm(cross(t[2] - t[1], t[3] - t[1]))
                for (p, w) in zip(leaf_rule.points, leaf_rule.weights)
                    y = B.local_to_global(t, p)
                    R = norm(y - x)
                    I += w * area2 * R^q
                    V += w * area2 * (y - rho0) * R^q
                end
                return
            end
            a, b, c = t
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            for child in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
                visit(child, level - 1)
            end
        end
        visit(triangle, 5)
        return I, V, d
    end
    # Above the face, beside it, in its plane outside it, on an edge's line.
    for x in (V3(0.3, 0.3, 0.4), V3(1.5, 0.5, 0.2), V3(-0.5, 0.2, 0.0), V3(1.6, 0.16, 0.0), V3(0.3, 0.3, -0.25))
        inner = B.near_correction_static_inner_integrals(triangle, normal, x, 3)
        for q in (-1, 0, 1, 2, 3)
            I, V, _ = brute(x, q)
            @test abs(inner.I[q] - I) <= 1e-11 * abs(I)
            @test norm(inner.V[q] - V) <= 1e-11 * max(norm(V), abs(I))
        end
        I, V, d = brute(x, -3)
        @test abs(inner.signed_omega - d * I) <= 1e-11 * max(abs(d * I), 1.0)
        @test norm(inner.V[-3] - V) <= 1e-10 * max(norm(V), 1.0)
    end
    # The solid angle of a face seen from just above its interior is 2 pi.
    centroid = (triangle[1] + triangle[2] + triangle[3]) / 3
    inner = B.near_correction_static_inner_integrals(triangle, normal, centroid + 1e-9 * normal, 0)
    @test abs(inner.signed_omega - 2pi) < 1e-6
    inner = B.near_correction_static_inner_integrals(triangle, normal, centroid - 1e-9 * normal, 0)
    @test abs(inner.signed_omega + 2pi) < 1e-6
    # In the plane (the coplanar principal value) it is zero.
    @test B.near_correction_static_inner_integrals(triangle, normal, centroid, 0).signed_omega == 0

    # Term count: the schema's real-band rule (tail below 1e-9 of the static term).
    @test B.near_correction_static_term_count(0.0) == 1
    for x in (0.1, 0.5, 1.0, 3.0, 6.0, 9.0, 12.0)
        n = B.near_correction_static_term_count(x)
        tail(m) = x^m / factorial(big(m - 1)) / (1 - x / m)
        @test n > x && tail(n) <= 1e-9
        @test n - 1 <= x || tail(n - 1) > 1e-9
    end
end

@testset "static near correction: triangle distance and closeness" begin
    for seed in 1:40
        a = (V3(sin(seed), cos(2seed), 0.1sin(3seed)), V3(1 + 0.2cos(seed), 0.1, 0.0), V3(0.3, 1 + 0.1sin(seed), 0.2))
        shift = V3(0.4cos(5seed), 0.4sin(7seed), 0.3 + 0.4sin(11seed))
        b = (a[1] + shift + V3(0.3, 0, 0), a[2] + shift + V3(0, 0.2, 0.1), a[3] + shift)
        result = B.near_correction_triangle_distance(a, b)
        # The witness points lie on the faces and realise the distance.
        @test abs(norm(result.test_point - result.trial_point) - result.distance) < 1e-14
        @test norm(B._near_static_closest_point_on_triangle(result.test_point, a...) - result.test_point) < 1e-12
        @test norm(B._near_static_closest_point_on_triangle(result.trial_point, b...) - result.trial_point) < 1e-12
        # No sampled point pair is closer.
        sampled = Inf
        for i in 0:12, j in 0:(12 - i), k in 0:12, l in 0:(12 - k)
            x = a[1] + (i / 12) * (a[2] - a[1]) + (j / 12) * (a[3] - a[1])
            y = b[1] + (k / 12) * (b[2] - b[1]) + (l / 12) * (b[3] - b[1])
            sampled = min(sampled, norm(x - y))
        end
        @test result.distance <= sampled + 1e-14
    end
    sliver = (V3(0, 0, 0), V3(1, 0, 0), V3(0.5, 0.02, 0))
    @test B.near_correction_pair_closeness(sliver, sliver, (true, true, true), (true, true, true)) ≈ 0.02 atol = 1e-15
end

"""Every ordered pair, every transform, classified without the spatial search."""
function exhaustive_selection(mesh, mode; separation=0.5, singular_closeness=0.3)
    transforms = collect(B.symmetry_transforms(mode; include_identity=true))
    found = Dict{Tuple{Int,Int,Int},Tuple{Int,Float64}}()
    for (t, transform) in enumerate(transforms), i in eachindex(mesh.faces), j in eachindex(mesh.faces)
        test = mesh.face_vertices[i]
        trial = B.reflect_vertices(transform, mesh.face_vertices[j])
        info = t == 1 ? B.adjacency_info(mesh.faces[i], mesh.faces[j]) :
            B.geometric_adjacency_info(test, trial; tolerance=1e-8)
        if info.kind == :regular
            dmax = max(B._near_static_diameter(test), B._near_static_diameter(trial))
            s = B.near_correction_triangle_distance(test, trial).distance / dmax
            s < separation && (found[(t, i, j)] = (0, s))
        else
            flags(v) = (1 in v, 2 in v, 3 in v)
            c = B.near_correction_pair_closeness(test, trial, flags(info.test_vertices), flags(info.trial_vertices))
            c < singular_closeness && (found[(t, i, j)] = (B._near_static_kind(info), c))
        end
    end
    return found
end

@testset "static near correction: two-tier selection" begin
    for (mode, mesh) in ((:off, slab_mesh()), (:x, slab_mesh(n=3, open_x0=true)),
                         (:xy, slab_mesh(n=3, open_x0=true, open_y0=true)),
                         (:ground, slab_mesh(n=3, origin=V3(0.05, 0.002, 0.05))))
        selection = near_correction_static_selection(mesh, mode)
        expected = exhaustive_selection(mesh, mode)
        got = Dict((p.transform, p.test_index, p.trial_index) => (p.kind, p.measure) for p in selection.pairs)
        @test length(got) == length(selection.pairs)
        @test keys(got) == keys(expected)
        @test all(got[key][1] == expected[key][1] && got[key][2] ≈ expected[key][2] for key in keys(expected))
        for pair in selection.pairs
            if pair.kind == B.NEAR_STATIC_KIND_REGULAR
                @test pair.tier == (pair.measure < 0.1 ? 1 : 2)
                @test pair.rule_order == (pair.tier == 1 ? 0 : pair.measure < 0.25 ? 16 : 8)
            else
                @test pair.tier == (pair.measure < 0.15 ? 1 : 2)
                @test pair.rule_order == (pair.tier == 1 ? 0 : 12)
            end
        end
        counts = near_correction_static_counts(selection)
        @test counts["total"] == length(selection.pairs)
        @test counts["tier1_regular"] + counts["tier1_singular"] + counts["band_regular"] + counts["band_singular"] == counts["total"]
        mode in (:x, :xy, :ground) && @test counts["image"] > 0
    end
    # The thin slab's facing walls (s = 0.005 / 0.0707) are tier 1, its side strips singular tier 1.
    selection = near_correction_static_selection(slab_mesh(), :off)
    @test any(p -> p.kind == 0 && p.tier == 1, selection.pairs)
    @test any(p -> p.kind != 0 && p.tier == 1, selection.pairs)
    # Zero thresholds select nothing; inconsistent tiers are refused.
    @test isempty(near_correction_static_selection(slab_mesh(), :off; separation=0.0, singular_closeness=0.0,
        tier1_separation=0.0, tier1_closeness=0.0).pairs)
    @test_throws ErrorException near_correction_static_selection(slab_mesh(), :off; tier1_separation=0.6)
    @test_throws ErrorException near_correction_static_selection(slab_mesh(), :off; tier1_closeness=0.4)
end

@testset "static near correction: contraction equals BEAT's pair kernel" begin
    te = (V3(0, 0, 0), V3(0.1, 0, 0), V3(0.03, 0.08, 0))
    cases = [
        # Separated (s about 0.3): band tensor 16 and tier 1 against tensor 40.
        ("separated", te, (V3(0.02, 0.02, 0.03), V3(0.12, 0.03, 0.035), V3(0.03, 0.11, 0.04)), 0, (0, 0, 0, 0, 0)),
        ("edge 90", te, (V3(0.1, 0, 0), V3(0, 0, 0), V3(0.05, 0, 0.07)), 2,
            B.singular_orientation_key(B.adjacency_info((1, 2, 3), (2, 1, 4)))),
        ("vertex", te, (V3(0, 0, 0), V3(-0.06, 0.02, 0.05), V3(-0.08, -0.05, 0.01)), 3,
            B.singular_orientation_key(B.adjacency_info((1, 2, 3), (1, 5, 6)))),
        ("coincident", te, te, 1, B.singular_orientation_key(B.adjacency_info((1, 2, 3), (1, 2, 3)))),
    ]
    duffy_base(order) = Dict(k => B.duffy_rule(Float64, order, k) for k in (:coincident, :edge_adjacent, :vertex_adjacent))
    for (name, test, trial, kind, orientation) in cases
        nx = face_normal(test); ny = face_normal(trial)
        reference_rule = if kind == 0
            B._beat_cpu_tensor_product_rule(B.tensor_triangle_rule(Float64, 40))
        else
            rules = B.DuffyRule{Float64}[]
            info = B.near_correction_static_adjacency(B.NearCorrectionStaticPair(0, 0, 1, kind, 1, 0, 0.0, orientation))
            index = B.rule_for_singular_orientation!(rules, Dict{NTuple{5,Int},Int}(), duffy_base(24), info)
            (rules[index].test_points, rules[index].trial_points, rules[index].weights)
        end
        for (tier, order, tolerance) in ((1, 0, 1e-6), (2, kind == 0 ? 16 : 12, 1e-4))
            for convention in (NEGATIVE_TIME_PHASOR, POSITIVE_TIME_PHASOR), k in (0.3, 3.0, 30.0)
                with_phasor_convention(convention) do
                    signed_k = outgoing_wavenumber(k)
                    cache = pair_cache(test, trial, nx, ny, kind, orientation, tier, order, k)
                    blocks = near_correction_static_blocks(cache, 1, signed_k)
                    reference = kernel_blocks(test, trial, nx, ny, signed_k, reference_rule...)
                    A, C = bm_blocks(blocks, signed_k)
                    Ar, Cr = bm_blocks(reference, signed_k)
                    @test relative(A, Ar) < tolerance
                    @test relative(C, Cr) < tolerance
                    for field in (:single_layer, :double_layer, :adjoint_double_layer, :hypersingular)
                        norm(getfield(reference, field)) > 0 &&
                            @test relative(getfield(blocks, field), getfield(reference, field)) < tolerance
                    end
                end
            end
        end
    end
    # Beyond the cache's k_max the contraction refuses rather than truncate.
    cache = pair_cache(te, te, face_normal(te), face_normal(te), 1, (1, 0, 0, 0, 0), 1, 0, 3.0)
    @test_throws ErrorException near_correction_static_blocks(cache, 1, 3.1)
end

const GOLDEN = joinpath(@__DIR__, "fixtures", "near_correction_static_golden.json")

@testset "static near correction: golden pair vectors" begin
    golden = JSON.parsefile(GOLDEN)
    @test golden["schema"] == "near-correction-static-golden"
    @test golden["values_per_term"] == 25
    terms = golden["terms"]
    @test length(golden["pairs"]) >= 180
    vec3(v) = V3(Float64.(v)...)
    tri(v) = (vec3(v[1]), vec3(v[2]), vec3(v[3]))
    tier_errors = Dict(1 => 0.0, 2 => 0.0)
    known_gaps = 0
    checked = 0
    for record in golden["pairs"]
        test = tri(record["test"]); trial = tri(record["trial"])
        nx = vec3(record["test_normal"]); ny = vec3(record["trial_normal"])
        kind = Dict("regular" => 0, "coincident" => 1, "edge_adjacent" => 2, "vertex_adjacent" => 3)[record["kind"]]
        orientation = Tuple(Int.(record["orientation"]))
        tier = record["tier"]
        reference = Float64.(record["moments"])
        # The schema's derived values are consistent.
        for n in 0:(terms - 1)
            block = reference[25n+1:25n+25]
            @test block[22] ≈ block[13] + block[14] + block[15]
            @test block[25] ≈ sum(block[13:21])
        end
        # Classification is reproducible from the geometry.
        scale = max(B._near_static_diameter(test), B._near_static_diameter(trial))
        info = B.geometric_adjacency_info(test, trial; tolerance=1e-10 * scale)
        @test B._near_static_kind(info) == kind
        measure = kind == 0 ? B.near_correction_triangle_distance(test, trial).distance / scale :
            B.near_correction_pair_closeness(test, trial, (1 in info.test_vertices, 2 in info.test_vertices, 3 in info.test_vertices),
                (1 in info.trial_vertices, 2 in info.trial_vertices, 3 in info.trial_vertices))
        @test measure ≈ record["measure"] rtol = 1e-12
        # Production moments (the pair's own tier and rule) against the reference.
        # A record flagged `exceeds_tier_gate` is a known gap of the
        # classification (a fold the vertex-based closeness does not see, or a
        # band pair Duffy 12 does not resolve to 1e-4): its gate is expected to
        # fail, and @test_broken turns into an error if it starts to pass.
        gate = tier == 1 ? 1e-6 : 1e-4
        known_gap = record["exceeds_tier_gate"]
        tier == 1 && @test !known_gap
        known_gap && (known_gaps += 1)
        moments = B.near_correction_static_pair_moments(test, trial, nx, ny, kind, orientation, tier, record["rule_order"], terms)
        static = reference[1:21]
        d_scale = max(norm(static[1:12]), norm(static[13:21]) / scale)
        within = norm(moments[13:21] .- static[13:21]) <= gate * norm(static[13:21]) &&
            norm(moments[1:12] .- static[1:12]) <= gate * d_scale
        if known_gap
            @test_broken within
        else
            @test within
        end
        # Per block, contracted at k * diameter = 0.05, 0.3 and 1 (both caches truncated alike).
        cx = B.surface_curls(test, nx); cy = B.surface_curls(trial, ny)
        for kd in (0.05, 0.3, 1.0)
            k = kd / scale
            mine = pair_cache(test, trial, nx, ny, kind, orientation, tier, record["rule_order"], k; terms=terms, cx=cx, cy=cy)
            theirs = deepcopy(mine)
            for n in 0:(terms - 1)
                theirs.data[21n+1:21n+21] .= reference[25n+1:25n+21]
            end
            A, C = bm_blocks(near_correction_static_blocks(mine, 1, k), k)
            Ar, Cr = bm_blocks(near_correction_static_blocks(theirs, 1, k), k)
            error = max(relative(A, Ar), relative(C, Cr))
            known_gap || (tier_errors[tier] = max(tier_errors[tier], error))
            known_gap || @test error < gate
        end
        # Where the independent check converged, it agrees with the reference.
        if record["check"]["method"] != "none" && record["check"]["rule_agreement"] < 1e-9
            @test record["check"]["reference_difference"] < 1e-8
            checked += 1
        end
    end
    @test checked >= 40
    @test known_gaps <= 15
    @info "golden pair vectors: largest block error" tier1 = tier_errors[1] band = tier_errors[2] known_gaps checked
end

@testset "static near correction: cache on a thin slab" begin
    for mode in (:off, :xy)
        mesh = mode == :off ? slab_mesh() : slab_mesh(n=3, open_x0=true, open_y0=true)
        selection = near_correction_static_selection(mesh, mode)
        k_max = 30.0
        cache = build_near_correction_static_moments(mesh, selection; k_max=k_max)
        @test length(cache.terms) == length(selection.pairs)
        @test cache.tier1_unconverged == 0
        @test cache.k_max == k_max
        # The cache's blocks are the per-pair moments of each pair as integrated.
        for index in unique(round.(Int, range(1, length(selection.pairs), length=25)))
            pair = selection.pairs[index]
            transform = selection.transforms[pair.transform]
            test = mesh.face_vertices[pair.test_index]
            trial = B.reflect_vertices(transform, mesh.face_vertices[pair.trial_index])
            nx = mesh.normals[pair.test_index]
            ny = B.reflect_normal(transform, mesh.normals[pair.trial_index])
            moments = B.near_correction_static_pair_moments(test, trial, nx, ny, pair.kind, pair.orientation,
                pair.tier, pair.rule_order, cache.terms[index])
            offset = cache.offsets[index]
            @test cache.data[offset+1:offset+length(moments)] == moments
            # Contracted blocks equal BEAT's kernel on the reflected trial face (tensor 40 or Duffy 24).
            if pair.kind == 0 && pair.measure >= 0.1
                rule = B._beat_cpu_tensor_product_rule(B.tensor_triangle_rule(Float64, 40))
                cx = B.surface_curls(test, nx)
                cy = map(c -> B.reflect_curl(transform, c), B.surface_curls(mesh.face_vertices[pair.trial_index], mesh.normals[pair.trial_index]))
                S = zeros(ComplexF64, 3, 1); D = zeros(ComplexF64, 3, 3); K = zeros(ComplexF64, 3, 1); H = zeros(ComplexF64, 3, 3)
                jac = 4 * mesh.areas[pair.test_index] * mesh.areas[pair.trial_index]
                B._beat_cpu_accumulate_pair!(S, D, K, H, (1, 2, 3), (1, 2, 3), 1, test, trial, nx, ny, cx, cy, dot(nx, ny), jac, 3.0, rule...)
                blocks = near_correction_static_blocks(cache, index, 3.0)
                A, C = bm_blocks(blocks, 3.0)
                Ar, Cr = bm_blocks((single_layer=vec(S), double_layer=D, adjoint_double_layer=vec(K), hypersingular=H), 3.0)
                @test relative(A, Ar) < 1e-4
                @test relative(C, Cr) < 1e-4
            end
        end
    end
    # A frequency range beyond the real band is refused with the remedy.
    mesh = slab_mesh()
    selection = near_correction_static_selection(mesh, :off)
    @test_throws ErrorException build_near_correction_static_moments(mesh, selection; k_max=1.0e4)
    @test_throws ErrorException build_near_correction_static_moments(mesh, selection; k_max=-1.0)
    # An empty selection builds an empty cache.
    empty = near_correction_static_selection(mesh, :off; separation=0.0, singular_closeness=0.0,
        tier1_separation=0.0, tier1_closeness=0.0)
    @test isempty(build_near_correction_static_moments(mesh, empty; k_max=10.0).data)
end

end
