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

include(joinpath(@__DIR__, "near_correction_static_helpers.jl"))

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
function exhaustive_selection(mesh, mode)
    transforms = collect(B.symmetry_transforms(mode; include_identity=true))
    thresholds = B.NearCorrectionStaticSelection(B.SymmetryTransform[], B.NearCorrectionStaticPair[], 0.5, 0.3, 0.1, 0.15, 0.25)
    found = Dict{Tuple{Int,Int,Int},Tuple{Int,Float64}}()
    for (t, transform) in enumerate(transforms), i in eachindex(mesh.faces), j in eachindex(mesh.faces)
        test = map(v -> SVector{3,Float64}(v), mesh.face_vertices[i])
        trial = map(v -> SVector{3,Float64}(v), B.reflect_vertices(transform, mesh.face_vertices[j]))
        info = t == 1 ? B.adjacency_info(mesh.faces[i], mesh.faces[j]) :
            B.geometric_adjacency_info(test, trial; tolerance=1e-8)
        class = near_correction_static_classify(test, trial, info, thresholds)
        class === nothing || (found[(t, i, j)] = (class.kind, class.measure))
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
    @test_throws ErrorException near_correction_static_selection(slab_mesh(), :off; band_tensor_split=0.7)
    # Keyword-only calls that never name the split take 0.25 clamped into the band.
    @test near_correction_static_selection(slab_mesh(), :off; separation=0.2).band_tensor_split == 0.2
    @test near_correction_static_selection(slab_mesh(), :off; tier1_separation=0.3).band_tensor_split == 0.3
    @test near_correction_static_selection(slab_mesh(), :off).band_tensor_split == 0.25
    narrow = near_correction_static_selection(slab_mesh(), :off; separation=0.2)
    @test all(p -> p.kind != 0 || p.tier == 1 || p.rule_order == 16, narrow.pairs)
    @test_throws ErrorException near_correction_static_selection(slab_mesh(), :off; tier1_closeness=0.4)
end

@testset "static near correction: folds and right-angle skew go to tier 1" begin
    selection = B.NearCorrectionStaticSelection(B.SymmetryTransform[], B.NearCorrectionStaticPair[], 0.5, 0.3, 0.1, 0.15, 0.25)
    class(t, u) = near_correction_static_classify(t, u, B.geometric_adjacency_info(t, u; tolerance=1e-8), selection)
    a, b, c = V3(0, 0, 0), V3(0.08, 0, 0), V3(0.028, 0.065, 0)
    # A trial face on edge (b, a) whose free vertex sits `height` from the edge at `along` of it,
    # turned `angle` degrees about the edge from the test face (0 folds it onto the test face).
    hinged(height, along, angle) = (b, a, a + along * (b - a) + height * V3(0, cosd(angle), sind(angle)))
    # A skewed fin (free vertex beyond the edge's end): closeness is the trial face's inverse aspect.
    for (height, angle, tier) in ((0.043, 30, 1), (0.043, 89.99, 2), (0.043, 120, 2),
                                  (0.03, 90, 1), (0.03, 105, 2), (0.05, 45, 1))
        result = class((a, b, c), hinged(height, 1.4, angle))
        @test result.kind == B.NEAR_STATIC_KIND_EDGE && 0.15 <= result.measure < 0.3
        @test result.tier == tier
        @test B.near_correction_pair_opening_cosine((a, b, c), hinged(height, 1.4, angle), (true, true, false),
            (true, true, false)) ≈ cosd(angle) atol = 1e-12
    end
    # A vertex contact whose far edge passes 0.5 mm over the test face while both free vertices
    # project outside it: closeness stays in the band, the fold distance does not.
    trial = (a, V3(0.06, -0.03, 0.0005), V3(-0.02, 0.07, 0.0005))
    result = class((a, b, c), trial)
    @test result.kind == B.NEAR_STATIC_KIND_VERTEX && result.measure >= 0.15 && result.tier == 1
    @test B.near_correction_pair_fold_distance((a, b, c), trial, (true, false, false), (true, false, false)) < 0.01
    open_trial = (a, V3(-0.05, -0.03, 0.02), V3(-0.03, -0.06, 0.03))
    @test B.near_correction_pair_fold_distance((a, b, c), open_trial, (true, false, false), (true, false, false)) > 0.15
    # The fold tests only promote: P is the same set, and coincident pairs are untouched.
    @test B.near_correction_pair_fold_distance((a, b, c), (a, b, c), (true, true, true), (true, true, true)) == Inf
    @test isnan(B.near_correction_pair_opening_cosine((a, b, c), trial, (true, false, false), (true, false, false)))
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
            # Up to k * reach = 11.5, near the real band's limit (about 50 terms).
            reach = maximum(norm(a - b) for a in test, b in trial)
            for convention in (NEGATIVE_TIME_PHASOR, POSITIVE_TIME_PHASOR), k in (0.3, 3.0, 30.0, 11.5 / reach)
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

"""Static moments (n = 0) of a separated pair by graded composite quadrature.

Both faces are split four ways, recursively, until each leaf pair is at least
`eta` times its larger diameter apart; each leaf pair then gets a conical
tensor rule of order `order` per face, with the parent faces' P1 bases. An
algorithm independent of the exact inner integrals.
"""
function graded_static_moments(test, trial, nx, ny; eta=1.5, order=6, depth=9)
    rule = B.tensor_triangle_rule(Float64, order)
    reference = (SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(0.0, 1.0))
    jac = norm(cross(test[2] - test[1], test[3] - test[1])) * norm(cross(trial[2] - trial[1], trial[3] - trial[1])) / (4pi)
    m = zeros(21)
    refarea2(t) = abs((t[2][1] - t[1][1]) * (t[3][2] - t[1][2]) - (t[3][1] - t[1][1]) * (t[2][2] - t[1][2]))
    children(t) = ((t[1], (t[1] + t[2]) / 2, (t[1] + t[3]) / 2), ((t[1] + t[2]) / 2, t[2], (t[2] + t[3]) / 2),
                   ((t[1] + t[3]) / 2, (t[2] + t[3]) / 2, t[3]), ((t[1] + t[2]) / 2, (t[2] + t[3]) / 2, (t[1] + t[3]) / 2))
    physical(face, t) = map(p -> B.local_to_global(face, p), t)
    function leaf(ta, tb)
        wa = refarea2(ta); wb = refarea2(tb)
        for (pa, w1) in zip(rule.points, rule.weights), (pb, w2) in zip(rule.points, rule.weights)
            ra = ta[1] + pa[1] * (ta[2] - ta[1]) + pa[2] * (ta[3] - ta[1])
            rb = tb[1] + pb[1] * (tb[2] - tb[1]) + pb[2] * (tb[3] - tb[1])
            x = B.local_to_global(test, ra); y = B.local_to_global(trial, rb)
            delta = y - x; r = norm(delta)
            w = w1 * w2 * wa * wb * jac
            phi = B.p1_values(ra); psi = B.p1_values(rb)
            for i in 1:3
                m[9 + i] += w * phi[i] * (-dot(delta, nx)) / r^3
                for j in 1:3
                    m[3(i - 1) + j] += w * phi[i] * psi[j] * dot(delta, ny) / r^3
                    m[12 + 3(i - 1) + j] += w * phi[i] * psi[j] / r
                end
            end
        end
    end
    function visit(ta, tb, level)
        A = physical(test, ta); Bt = physical(trial, tb)
        da = B._near_static_diameter(A); db = B._near_static_diameter(Bt)
        if B.near_correction_triangle_distance(A, Bt).distance >= eta * max(da, db) || level >= depth
            leaf(ta, tb)
        elseif da > 1.5db
            foreach(c -> visit(c, tb, level + 1), children(ta))
        elseif db > 1.5da
            foreach(c -> visit(ta, c, level + 1), children(tb))
        else
            for c in children(ta), d in children(tb)
                visit(c, d, level + 1)
            end
        end
    end
    visit(reference, reference, 0)
    return m
end

@testset "static near correction: tier 1 separated pairs against graded quadrature" begin
    test = (V3(0, 0, 0), V3(0.08, 0, 0), V3(0.028, 0.065, 0))
    cases = (
        # Parallel walls overlapping at s = 0.03, and a tilted neighbour across a gap at s = 0.02.
        (map(v -> v + V3(0.01, 0.005, 0.0024), (test[1], test[3], test[2])), 1e-6),
        ((V3(0.07, -0.0016, 0.0), V3(0.0, -0.0016, 0.0), V3(0.035, -0.05, 0.03)), 1e-6),
    )
    for (trial, tolerance) in cases
        nx = face_normal(test); ny = face_normal(trial)
        exact = B.near_correction_static_pair_moments(test, trial, nx, ny, 0, (0, 0, 0, 0, 0), 1, 0, 1)
        graded = graded_static_moments(test, trial, nx, ny)
        scale = max(B._near_static_diameter(test), B._near_static_diameter(trial))
        @test norm(exact[13:21] .- graded[13:21]) <= tolerance * norm(graded[13:21])
        @test norm(exact[1:12] .- graded[1:12]) <= tolerance * max(norm(graded[1:12]), norm(graded[13:21]) / scale)
    end
end

const GOLDEN = joinpath(@__DIR__, "fixtures", "near_correction_static_golden.json")

@testset "static near correction: golden pair vectors" begin
    manifest = JSON.parsefile(joinpath(@__DIR__, "fixtures", "manifest.json"))
    entry = only(filter(f -> f["file"] == basename(GOLDEN), manifest["fixtures"]))
    @test bytes2hex(open(sha256, GOLDEN)) == entry["sha256"]
    golden = JSON.parsefile(GOLDEN)
    @test golden["schema"] == "near-correction-static-golden"
    @test golden["values_per_term"] == 25
    terms = golden["terms"]
    @test length(golden["pairs"]) >= 180
    vec3(v) = V3(Float64.(v)...)
    tri(v) = (vec3(v[1]), vec3(v[2]), vec3(v[3]))
    tier_errors = Dict(1 => 0.0, 2 => 0.0)
    checked = 0
    recomputed = 0
    c = golden["classification"]
    selection = B.NearCorrectionStaticSelection(B.SymmetryTransform[], B.NearCorrectionStaticPair[],
        c["separation"], c["singular_closeness"], c["tier1_separation"], c["tier1_closeness"], c["band_tensor_split"])
    @test (c["separation"], c["singular_closeness"], c["tier1_separation"], c["tier1_closeness"], c["band_tensor_split"]) ==
        (0.5, 0.3, 0.1, 0.15, 0.25)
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
        info = B.geometric_adjacency_info(test, trial; tolerance=1e-8)
        class = near_correction_static_classify(test, trial, info, selection)
        @test class !== nothing
        class === nothing && continue
        @test class.kind == kind && class.tier == tier && class.rule_order == record["rule_order"] &&
            class.orientation == orientation
        @test class.measure ≈ record["measure"] rtol = 1e-12
        # Production moments (the pair's own tier and rule) against the reference.
        # Every pair meets its tier's gate: the folds and skewed contacts that
        # Duffy 12 did not resolve are tier 1 by the fold test of the
        # classification, and none is flagged `exceeds_tier_gate` any more.
        gate = tier == 1 ? 1e-6 : 1e-4
        @test !record["exceeds_tier_gate"]
        moments = B.near_correction_static_pair_moments(test, trial, nx, ny, kind, orientation, tier, record["rule_order"], terms)
        static = reference[1:21]
        d_scale = max(norm(static[1:12]), norm(static[13:21]) / scale)
        within = norm(moments[13:21] .- static[13:21]) <= gate * norm(static[13:21]) &&
            norm(moments[1:12] .- static[1:12]) <= gate * d_scale
        @test within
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
            tier_errors[tier] = max(tier_errors[tier], error)
            @test error < gate
        end
        # Where the independent check converged, it agrees with the reference;
        # every fifth tensor check is recomputed here.
        if record["check"]["method"] != "none" && record["check"]["rule_agreement"] < 1e-9
            @test record["check"]["reference_difference"] < 1e-8
            checked += 1
            if record["check"]["method"] == "tensor_40_48" && checked % 5 == 0
                m40 = B._near_static_tensor_moments(test, trial, nx, ny, B.tensor_triangle_rule(Float64, 40), terms)
                reference21 = vcat([reference[25n+1:25n+21] for n in 0:(terms - 1)]...)
                @test norm(m40 .- reference21) < 1e-8 * norm(reference21)
                recomputed += 1
            end
        end
    end
    @test checked >= 40
    @test recomputed >= 3
    @info "golden pair vectors: largest block error" tier1 = tier_errors[1] band = tier_errors[2] checked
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
    # A Float32 mesh (the source driver's) gives the kernel's blocks too,
    # coincident pairs included: its normals are tilted by about 1e-8.
    mesh64 = slab_mesh(n=3)
    mesh32 = BoundaryMesh([SVector{3,Float32}(v) for v in mesh64.vertices], mesh64.faces, mesh64.physical_tags)
    selection = near_correction_static_selection(mesh32, :off)
    cache = build_near_correction_static_moments(mesh32, selection; k_max=30.0)
    duffy_base = Dict(k => B.duffy_rule(Float64, 24, k) for k in (:coincident, :edge_adjacent, :vertex_adjacent))
    coincident_checked = 0
    regular_checked = 0
    for (index, pair) in enumerate(selection.pairs)
        if pair.kind == 0 && pair.measure >= 0.1
            regular_checked < 30 || continue
            regular_checked += 1
        elseif pair.kind != B.NEAR_STATIC_KIND_COINCIDENT
            continue
        end
        test = map(v -> SVector{3,Float64}(v), mesh32.face_vertices[pair.test_index])
        trial = map(v -> SVector{3,Float64}(v), mesh32.face_vertices[pair.trial_index])
        nx = SVector{3,Float64}(mesh32.normals[pair.test_index]); ny = SVector{3,Float64}(mesh32.normals[pair.trial_index])
        rule = if pair.kind == 0
            B._beat_cpu_tensor_product_rule(B.tensor_triangle_rule(Float64, 40))
        else
            rules = B.DuffyRule{Float64}[]
            i = B.rule_for_singular_orientation!(rules, Dict{NTuple{5,Int},Int}(), duffy_base, B.near_correction_static_adjacency(pair))
            (rules[i].test_points, rules[i].trial_points, rules[i].weights)
        end
        reference = kernel_blocks(test, trial, nx, ny, 3.0, rule...)
        A, C = bm_blocks(near_correction_static_blocks(cache, index, 3.0), 3.0)
        Ar, Cr = bm_blocks(reference, 3.0)
        @test relative(A, Ar) < 1e-4
        @test relative(C, Cr) < 1e-4
        pair.kind == B.NEAR_STATIC_KIND_COINCIDENT && (coincident_checked += 1)
    end
    @test coincident_checked > 0 && regular_checked > 0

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
