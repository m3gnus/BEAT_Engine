# Generate the golden pair vectors of the static near-correction moments.
#
#   julia --threads=8 --project=<engine>/julia_local scripts/near_correction_static_golden.jl <output.json>
#
# About 200 synthetic triangle pairs (no project geometry): coincident faces
# down to slivers, edge- and vertex-adjacent pairs from thin folds to 90 degree
# caps and coplanar fans, parallel walls and caps at small gaps, coplanar gaps
# across slivers, and mirror-image pairs at a symmetry plane. For each pair the
# file records its geometry as integrated, its classification (kind, tier,
# rule) and the first eight Taylor terms of its moments in the 25-value schema,
# computed with the exact inner integrals and a far tighter outer rule than
# production (tolerance 1e-11, contact floor 1e-9 of the smaller height).
# Independent checks are recorded per pair: Sauter-Schwab orders 24 and 32 for
# touching pairs with closeness >= 0.15, conical tensor orders 40 and 48 for
# separated pairs with s >= 0.1.
using LinearAlgebra, StaticArrays, Printf, JSON, Random

if !isdefined(@__MODULE__, :BeatEngineCore)
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
end
using .BeatEngineCore
const B = BeatEngineCore
const V3 = SVector{3,Float64}
const TERMS = 8

face_normal(t) = normalize(cross(t[2] - t[1], t[3] - t[1]))

# 21-value moments (BEAT layout) to the 25-value schema: Md (9), Mk (3), Mg (9),
# Ms (3, row sums of Mg), Mt (total of Mg), per term.
function schema25(m21::Vector{Float64}, terms::Int)
    out = Float64[]
    for n in 0:(terms - 1)
        block = m21[21n+1:21n+21]
        g = block[13:21]
        append!(out, block)
        append!(out, (g[1] + g[2] + g[3], g[4] + g[5] + g[6], g[7] + g[8] + g[9]))
        push!(out, sum(g))
    end
    return out
end

function classify(test, trial)
    scale = max(maximum(norm(test[i] - test[mod1(i + 1, 3)]) for i in 1:3),
                maximum(norm(trial[i] - trial[mod1(i + 1, 3)]) for i in 1:3))
    info = B.geometric_adjacency_info(test, trial; tolerance=1e-10 * scale)
    kind = info.kind == :coincident ? 1 : info.kind == :edge_adjacent ? 2 : info.kind == :vertex_adjacent ? 3 : 0
    if kind == 0
        measure = B.near_correction_triangle_distance(test, trial).distance / scale
        tier = measure < 0.1 ? 1 : measure < 0.5 ? 2 : 0
        order = tier == 1 ? 0 : measure < 0.25 ? 16 : 8
        return (kind=kind, orientation=(0, 0, 0, 0, 0), measure=measure, tier=tier, rule_order=order)
    end
    flags(idx) = (1 in idx, 2 in idx, 3 in idx)
    measure = B.near_correction_pair_closeness(test, trial, flags(info.test_vertices), flags(info.trial_vertices))
    tier = measure < 0.15 ? 1 : measure < 0.3 ? 2 : 0
    return (kind=kind, orientation=B.singular_orientation_key(info), measure=measure, tier=tier, rule_order=tier == 1 ? 0 : 12)
end

const KIND_NAME = Dict(0 => "regular", 1 => "coincident", 2 => "edge_adjacent", 3 => "vertex_adjacent")

# --------------------------------------------------------------------------- geometry
const BASE = (V3(0, 0, 0), V3(0.08, 0, 0), V3(0.028, 0.065, 0))

"A triangle on edge (a, b) whose third vertex sits at `height` from the edge, at `along` of its
length, turned `angle` degrees about the edge from the side of `side` (0 = folded onto it)."
function hinge(a, b, side, height, along, angle)
    e = normalize(b - a)
    toward = side - a - dot(side - a, e) * e
    toward = normalize(toward)
    up = cross(e, toward)
    t = deg2rad(angle)
    return a + along * (b - a) + height * (cos(t) * toward + sin(t) * up)
end

function pairs_coincident()
    out = []
    for (index, inverse_aspect) in enumerate((0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.18, 0.22, 0.26, 0.29, 0.5, 0.85))
        # Longest edge 0.08 along x; apex height from 2A/d^2.
        for (shape, along) in (("apex-mid", 0.5), ("apex-end", 0.1))
            h = inverse_aspect * 0.08
            t = (V3(0, 0, 0.01), V3(0.08, 0, 0.01), V3(0.08 * along, h, 0.01))
            push!(out, ("coincident-$(shape)-$(index)", t, t))
        end
    end
    return out
end

function pairs_edge()
    out = []
    a, b, c = BASE
    for angle in (3, 10, 25, 45, 90, 120, 160, 180, 200, 270, 330, 357)
        for (shape, height, along) in (("normal", 0.06, 0.45), ("cap", 0.012, 0.5), ("sliver", 0.0045, 0.5), ("skew", 0.03, 1.4))
            # A skew face folded within 30 degrees onto the test face is a fin
            # whose free vertex projects outside the test face: the vertex-based
            # closeness does not see it (see the specification), so it is left out.
            shape == "skew" && (angle < 30 || angle > 330) && continue
            p = hinge(a, b, c, height, along, angle)
            push!(out, ("edge-$(shape)-$(angle)", (a, b, c), (b, a, p)))
        end
    end
    # A sliver test face against a normal trial face, and a sliver against a sliver.
    s = (V3(0, 0, 0), V3(0.08, 0, 0), V3(0.04, 0.004, 0))
    for angle in (5, 90, 180, 300)
        push!(out, ("edge-sliver-test-$(angle)", s, (s[2], s[1], hinge(s[1], s[2], s[3], 0.05, 0.4, angle))))
        push!(out, ("edge-sliver-sliver-$(angle)", s, (s[2], s[1], hinge(s[1], s[2], s[3], 0.005, 0.55, angle))))
    end
    return out
end

function pairs_vertex()
    out = []
    a, b, c = BASE
    rng = MersenneTwister(261127)
    for index in 1:90
        # Trial face from vertex a, spanned by two random directions; some
        # folded close to the test plane, some slivers.
        d1 = normalize(V3(randn(rng), randn(rng), randn(rng)))
        d2 = normalize(V3(randn(rng), randn(rng), randn(rng)))
        if index % 3 == 0
            d1 = normalize(V3(d1[1], d1[2], 0.05 * d1[3]))
            d2 = normalize(V3(d2[1], d2[2], 0.05 * d2[3] + 0.02))
        end
        if index % 4 == 0
            d2 = normalize(d1 + 0.06 * d2)
        end
        p = a + 0.07 * d1
        q = a + 0.05 * d2
        trial = (a, p, q)
        # Reject trial faces that cut through the test face: away from the
        # shared vertex, no point of either face may lie on the other.
        crosses = false
        for (one, other) in (((a, b, c), trial), (trial, (a, b, c))), i in 0:24, j in 0:(24 - i)
            (i + j) < 2 && continue
            y = one[1] + (i / 24) * (one[2] - one[1]) + (j / 24) * (one[3] - one[1])
            d = norm(y - B._near_static_closest_point_on_triangle(y, other...))
            d < 1e-3 * norm(y - a) && (crosses = true)
        end
        crosses && continue
        push!(out, ("vertex-$(index)", (a, b, c), trial))
    end
    return out
end

function pairs_regular()
    out = []
    t = BASE
    n = face_normal(t)
    for gap in (0.0004, 0.0016, 0.0048, 0.0096, 0.016, 0.024, 0.036)
        for (shape, shift) in (("overlap", V3(0, 0, 0)), ("half", V3(0.03, 0.02, 0)), ("offset-edge", V3(0.0, -0.066, 0)))
            u = map(v -> v + gap * n + shift, t)
            push!(out, ("parallel-$(shape)-$(gap)", t, (u[1], u[3], u[2])))
        end
        # A 90 degree cap facing the wall at the gap.
        cap = (V3(0.01, 0.02, gap), V3(0.07, 0.02, gap), V3(0.04, 0.02, gap + 0.03))
        push!(out, ("cap-$(gap)", t, cap))
    end
    # A small face edge-on to a wall (T-junction) and a small face parallel to it.
    for gap in (0.0004, 0.002, 0.006, 0.012, 0.02, 0.03)
        push!(out, ("edge-on-$(gap)", t, (V3(0.02, 0.01, gap), V3(0.045, 0.012, gap), V3(0.03, 0.011, gap + 0.02))))
        push!(out, ("small-parallel-$(gap)", t, (V3(0.03, 0.01, gap), V3(0.03, 0.025, gap), V3(0.042, 0.012, gap))))
    end
    # Random nearby faces.
    rng = MersenneTwister(261128)
    for index in 1:40
        centre = V3(0.03 + 0.03 * randn(rng), 0.02 + 0.03 * randn(rng), 0.0)
        size = 0.02 + 0.06 * rand(rng)
        d1 = normalize(V3(randn(rng), randn(rng), randn(rng)))
        d2 = normalize(cross(d1, V3(randn(rng), randn(rng), randn(rng))))
        lift = V3(0, 0, 0.001 + 0.03 * rand(rng)^2)
        u = (centre + lift, centre + lift + size * d1, centre + lift + 0.7size * normalize(d1 + 1.5d2))
        minimum(v[3] for v in u) > 2e-4 || continue
        push!(out, ("random-near-$(index)", t, u))
    end
    # Coplanar neighbours across a thin sliver gap.
    for gap in (4e-5, 4e-4, 4e-3, 0.012)
        u = (V3(0.08, -gap, 0), V3(0, -gap, 0), V3(0.04, -0.06, 0))
        push!(out, ("coplanar-gap-$(gap)", t, u))
        tilted = (V3(0.08, -gap, 0), V3(0, -gap, 0), V3(0.04, -0.05, 0.03))
        push!(out, ("tilted-gap-$(gap)", t, tilted))
    end
    return out
end

function pairs_image()
    out = []
    transform = B.SymmetryTransform(:x, SVector{3,Int}(-1, 1, 1), -1)
    reflect(t) = B.reflect_vertices(transform, t)
    for angle in (5, 10, 20, 30, 45, 60, 75, 85)
        # Edge on the plane x = 0, the face tilted `angle` degrees off it.
        a = V3(0, 0, 0); b = V3(0, 0.08, 0)
        p = V3(0.06 * sin(deg2rad(angle)), 0.03, 0.06 * cos(deg2rad(angle)))
        face = (a, b, p)
        push!(out, ("image-edge-$(angle)", face, reflect(face), transform))
        # Vertex on the plane.
        face = (a, V3(0.06 * sin(deg2rad(angle)), 0.07, 0.02), V3(0.05 * sin(deg2rad(angle)), -0.01, 0.06))
        push!(out, ("image-vertex-$(angle)", face, reflect(face), transform))
    end
    for gap in (0.0002, 0.0008, 0.002, 0.005, 0.008, 0.014, 0.02, 0.035)
        face = (V3(gap, 0, 0), V3(gap + 0.01, 0.08, 0), V3(gap + 0.05, 0.03, 0.04))
        push!(out, ("image-near-$(gap)", face, reflect(face), transform))
        flat = (V3(gap, 0, 0), V3(gap, 0.08, 0.0), V3(gap + 0.06, 0.03, 0.002))
        push!(out, ("image-near-flat-$(gap)", flat, reflect(flat), transform))
    end
    return out
end

# --------------------------------------------------------------------------- reference
function reference_record(name, test, trial, transform_signs; trial_normal=face_normal(trial))
    c = classify(test, trial)
    c.tier == 0 && return nothing
    nx = face_normal(test)
    ny = trial_normal
    started = time()
    ref = B._near_static_tier1_moments(test, trial, nx, ny, c.kind, c.orientation, TERMS;
        tolerance=1.0e-11, contact_floor=1.0e-9, max_panels=60000)
    elapsed = time() - started
    check = Dict{String,Any}("method" => "none")
    if c.kind != 0 && c.measure >= 0.15
        base(order) = Dict(k => B.duffy_rule(Float64, order, k) for k in (:coincident, :edge_adjacent, :vertex_adjacent))
        info = B.near_correction_static_adjacency(B.NearCorrectionStaticPair(0, 0, 1, c.kind, 2, 12, c.measure, c.orientation))
        moments(order) = begin
            rules = B.DuffyRule{Float64}[]
            index = B.rule_for_singular_orientation!(rules, Dict{NTuple{5,Int},Int}(), base(order), info)
            B._near_static_duffy_moments(test, trial, nx, ny, rules[index], TERMS)
        end
        m24 = moments(24); m32 = moments(32)
        check = Dict{String,Any}("method" => "sauter_schwab_24_32",
            "rule_agreement" => norm(m24 .- m32) / norm(m32), "reference_difference" => norm(ref.moments .- m32) / norm(m32))
    elseif c.kind == 0 && c.measure >= 0.1
        m40 = B._near_static_tensor_moments(test, trial, nx, ny, B.tensor_triangle_rule(Float64, 40), TERMS)
        m48 = B._near_static_tensor_moments(test, trial, nx, ny, B.tensor_triangle_rule(Float64, 48), TERMS)
        check = Dict{String,Any}("method" => "tensor_40_48",
            "rule_agreement" => norm(m40 .- m48) / norm(m48), "reference_difference" => norm(ref.moments .- m48) / norm(m48))
    end
    # How far production (the pair's own tier and rule) is from the reference,
    # static term: Mg relative to itself, Md and Mk relative to the larger of
    # their size and Mg over the diameter.
    production = B.near_correction_static_pair_moments(test, trial, nx, ny, c.kind, c.orientation, c.tier, c.rule_order, TERMS)
    scale = max(B._near_static_diameter(test), B._near_static_diameter(trial))
    g_scale = norm(ref.moments[13:21])
    production_difference = max(norm(production[13:21] .- ref.moments[13:21]) / g_scale,
        norm(production[1:12] .- ref.moments[1:12]) / max(norm(ref.moments[1:12]), g_scale / scale))
    return Dict{String,Any}(
        "id" => name,
        "production_static_difference" => production_difference,
        # The production rule of this pair's tier misses its gate (1e-6 tier 1,
        # 1e-4 band): a known gap of the classification, kept in the set.
        "exceeds_tier_gate" => production_difference > (c.tier == 1 ? 1e-6 : 1e-4),
        "kind" => KIND_NAME[c.kind],
        "image" => transform_signs != [1, 1, 1],
        "transform_signs" => transform_signs,
        "orientation" => collect(c.orientation),
        "measure" => c.measure,
        "tier" => c.tier,
        "rule_order" => c.rule_order,
        "test" => [collect(v) for v in test],
        "trial" => [collect(v) for v in trial],
        "test_normal" => collect(nx),
        "trial_normal" => collect(ny),
        "moments" => schema25(ref.moments, TERMS),
        "reference" => Dict("panels" => ref.panels, "floor_limited" => ref.floor_limited,
                            "converged" => ref.converged, "seconds" => round(elapsed; digits=3)),
        "check" => check,
    )
end

function main(output)
    cases = Any[]
    for (name, t, u) in vcat(pairs_coincident(), pairs_edge(), pairs_vertex(), pairs_regular())
        push!(cases, (name, t, u, [1, 1, 1], face_normal(u)))
    end
    for (name, t, u, transform) in pairs_image()
        # An image trial face keeps its reflected normal (the mirror flips the
        # vertex order but not the outward side).
        original = B.reflect_vertices(transform, u)
        push!(cases, (name, t, u, collect(transform.signs), B.reflect_normal(transform, face_normal(original))))
    end
    records = Vector{Any}(undef, length(cases))
    Threads.@threads :greedy for index in eachindex(cases)
        name, t, u, signs, ny = cases[index]
        records[index] = reference_record(name, t, u, signs; trial_normal=ny)
    end
    records = [r for r in records if r !== nothing]
    tiers = Dict(t => count(r -> r["tier"] == t, records) for t in (1, 2))
    println("pairs ", length(records), " (tier 1: ", tiers[1], ", band: ", tiers[2], ")")
    worst = maximum(r["check"]["method"] == "none" ? 0.0 : r["check"]["reference_difference"] for r in records)
    println("largest independent-check difference: ", worst)
    for tier in (1, 2)
        subset = [r for r in records if r["tier"] == tier]
        worst = maximum(r["production_static_difference"] for r in subset)
        println("tier ", tier, ": largest production static difference ", worst, " (",
            subset[argmax([r["production_static_difference"] for r in subset])]["id"], ")")
    end
    for r in records
        r["check"]["method"] != "none" && r["check"]["rule_agreement"] < 1e-9 &&
            r["check"]["reference_difference"] > 1e-8 && println("converged check above 1e-8: ", r["id"], " ", r["check"])
        r["production_static_difference"] > (r["tier"] == 1 ? 1e-6 : 1e-4) &&
            println("production above its tier's gate: ", r["id"], " tier ", r["tier"], " ", r["production_static_difference"])
        r["reference"]["converged"] || println("reference not converged: ", r["id"], " ", r["reference"])
    end
    document = Dict{String,Any}(
        "schema" => "near-correction-static-golden",
        "schema_version" => 1,
        "terms" => TERMS,
        "values_per_term" => 25,
        "layout" => vcat(["Md$(i)$(j)" for i in 1:3 for j in 1:3], ["Mk$(i)" for i in 1:3],
                         ["Mg$(i)$(j)" for i in 1:3 for j in 1:3], ["Ms$(i)" for i in 1:3], ["Mt"]),
        "definitions" => Dict(
            "Md" => "int int phi_i psi_j r^(n-3) (y-x).n_y / (4 pi)",
            "Mk" => "int int phi_i r^(n-3) (x-y).n_x / (4 pi)",
            "Mg" => "int int phi_i psi_j r^(n-1) / (4 pi)",
            "Ms" => "row sums of Mg", "Mt" => "total of Mg",
            "bases" => "phi_i, psi_j: P1 hat functions of the vertices in the listed order",
            "note" => "the r^(n-3) moments of n = 1 have coefficient 0 about k0 = 0 and are recorded as 0",
        ),
        "classification" => Dict("separation" => 0.5, "singular_closeness" => 0.3,
                                 "tier1_separation" => 0.1, "tier1_closeness" => 0.15, "band_tensor_split" => 0.25),
        "reference_method" => "exact inner integrals (Wilton/Graglia recursions), adaptive outer Gauss-Kronrod 7/15 " *
            "panels, estimated tolerance 1e-11, contact floor 1e-9 of the smaller face height",
        "pairs" => records,
    )
    open(output, "w") do io
        JSON.print(io, document, 1)
    end
    println("wrote ", output)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(length(ARGS) >= 1 ? ARGS[1] : "near_correction_static_golden.json")
end
