# Near and singular face-pair selection, shared by every BEAT driver.
#
# Two schemes live here. The "tensor" scheme (`near_correction_selection`) is
# the opt-in source-request correction: face pairs within a cutoff of combined
# face radii, re-integrated with a higher-order tensor rule. The "static"
# scheme (`near_correction_static_selection`) selects the two-tier set P of
# the near-field moment cache (`BeatEngineNearStatic.jl`): non-adjacent pairs
# by their true triangle distance and touching pairs by their closeness. Both
# drivers include this file through BeatEngineCore, so the selection has one
# owner.

export near_correction_order_for_ratio,
    near_correction_selection,
    near_correction_pairs,
    near_correction_static_selection,
    near_correction_static_counts,
    near_correction_static_classify,
    near_correction_triangle_distance,
    near_correction_pair_closeness,
    near_correction_pair_fold_distance,
    near_correction_pair_opening_cosine,
    NearCorrectionStaticPair,
    NearCorrectionStaticSelection

_near_correction_option(config, key::String, default) = haskey(config, key) ? config[key] : default

function near_correction_order_for_ratio(ratio::Real, top_order::Int)
    rho = 2 * Float64(ratio)
    rho <= 1.0 && return top_order
    bernstein = rho + sqrt(rho * rho - 1)
    required = ceil(Int, log(1.0e7) / (2 * log(bernstein)))
    return clamp(required, 4, top_order)
end
"""Select disjoint close face pairs for opt-in source-request correction.

The separation is measured relative to the sum of the faces' maximum vertex
radii about their centroids. Spatial buckets bound the candidate search, and
per-pair orders decrease with separation. The existing cache builder excludes
singular pairs, which are already integrated with Duffy rules.
"""
function near_correction_selection(config, mesh::BoundaryMesh{T}, symmetry_mode::Symbol) where {T<:AbstractFloat}
    Bool(_near_correction_option(config, "near_correction_enabled", false)) || return nothing
    cutoff = Float64(_near_correction_option(config, "near_correction_cutoff", 2.0))
    isfinite(cutoff) && cutoff > 0.0 || error("near_correction_cutoff must be finite and greater than zero.")
    top_order = Int(_near_correction_option(config, "near_correction_order", 8))
    top_order >= 4 || error("near_correction_order must be at least 4.")

    face_count = length(mesh.faces)
    face_count == 0 && return nothing
    radii = [
        maximum(norm(vertex - mesh.centroids[index]) for vertex in mesh.face_vertices[index])
        for index in 1:face_count
    ]
    maximum(radii) > 0 || return nothing

    identity_pairs = near_correction_pairs(mesh, radii, cutoff, top_order, nothing)
    # A symmetric solve assembles each face against the mirror images of every
    # other face as well, and those image pairs run closer than the identity
    # ones -- a face a millimetre off the symmetry plane sits a hair from its
    # own reflection. One cache carries one transform, so `:xy` needs three.
    image_selections = Tuple{Any,Vector{Tuple{Int,Int,Int}}}[]
    for transform in symmetry_image_transforms(symmetry_mode)
        pairs = near_correction_pairs(mesh, radii, cutoff, top_order, transform)
        pairs === nothing || push!(image_selections, (transform, pairs))
    end
    identity_pairs === nothing && isempty(image_selections) && return nothing
    return (
        identity_pairs=identity_pairs,
        image_selections=image_selections,
        cutoff=cutoff,
        top_order=top_order,
    )
end

"""Call `visit(i, j)` for every trial point j in the 27 cells around test point i.

Points are bucketed in cubes of edge `cell`; a caller whose candidate pairs
lie within `cell` of each other sees all of them.
"""
function _near_correction_bucket_pairs(visit, test_points, trial_points, cell)
    buckets = Dict{NTuple{3,Int},Vector{Int}}()
    cell_of(point) = (Int(floor(point[1] / cell)), Int(floor(point[2] / cell)), Int(floor(point[3] / cell)))
    for index in eachindex(trial_points)
        push!(get!(() -> Int[], buckets, cell_of(trial_points[index])), index)
    end
    for test_index in eachindex(test_points)
        base = cell_of(test_points[test_index])
        for dx in -1:1, dy in -1:1, dz in -1:1
            neighbours = get(buckets, (base[1] + dx, base[2] + dy, base[3] + dz), nothing)
            neighbours === nothing && continue
            for trial_index in neighbours
                visit(test_index, trial_index)
            end
        end
    end
    return nothing
end

"""Face pairs within `cutoff` combined face radii, optionally across a mirror.

With `transform === nothing` this is the self-domain search and a face is never
paired with itself; across a mirror the `i == j` pair is the one that matters
most, because that is a face against its own reflection.
"""
function near_correction_pairs(
    mesh::BoundaryMesh{T},
    radii::Vector{T},
    cutoff::Float64,
    top_order::Int,
    transform,
) where {T<:AbstractFloat}
    trial_centroids = transform === nothing ? mesh.centroids :
        [reflect_point(transform, centroid) for centroid in mesh.centroids]

    # Cell edge equals the largest search radius any pair can ask for, so the
    # 27-cell neighbourhood of a face is guaranteed to hold every candidate.
    cell = cutoff * 2 * maximum(radii)
    pairs = Tuple{Int,Int,Int}[]
    _near_correction_bucket_pairs(mesh.centroids, trial_centroids, cell) do test_index, trial_index
        transform === nothing && trial_index == test_index && return
        scale = radii[test_index] + radii[trial_index]
        scale > 0 || return
        ratio = norm(mesh.centroids[test_index] - trial_centroids[trial_index]) / scale
        ratio <= cutoff || return
        # Coincident and adjacent pairs already carry a Duffy
        # correction; the cache builder drops them either way, but
        # skipping the self-domain ones here keeps the list small.
        transform === nothing &&
            elements_are_adjacent(mesh.faces[test_index], mesh.faces[trial_index]) &&
            return
        push!(pairs, (test_index, trial_index, near_correction_order_for_ratio(ratio, top_order)))
    end
    return isempty(pairs) ? nothing : pairs
end

# ----------------------------------------------------------------------------
# Two-tier selection for the static scheme.
#
# Pair measures (docs/near-correction-static.md, "Pair classification"):
#   - s: exact triangle-to-triangle distance over the larger face diameter
#     (diameter = longest edge), for pairs that share no vertex;
#   - closeness: for pairs that share a vertex, an edge or the whole face, the
#     smaller inverse aspect 2A/diameter^2 of the two faces, and the distance
#     of every non-shared vertex of either face to the other face over the
#     larger diameter, whichever is smallest.
# Symmetry images are classified with `geometric_adjacency_info`, the
# criterion the image singular caches route by, so a pair near a symmetry
# plane is either singular or regular here exactly as it is in the assembly.

const NEAR_STATIC_KIND_REGULAR = 0
const NEAR_STATIC_KIND_COINCIDENT = 1
const NEAR_STATIC_KIND_EDGE = 2
const NEAR_STATIC_KIND_VERTEX = 3
const NEAR_STATIC_TIER_EXACT = 1
const NEAR_STATIC_TIER_BAND = 2

"""One selected ordered face pair of the static scheme.

`transform` indexes `NearCorrectionStaticSelection.transforms` (1 is the
identity; the trial face is reflected by the others). `kind` is one of the
`NEAR_STATIC_KIND_*` codes and `orientation` the pair's
`singular_orientation_key` (zeros for a regular pair). Tier 1 pairs get exact
static inner integrals; band pairs (tier 2) a fixed Gauss rule of
`rule_order`: a conical tensor rule for regular pairs, a Sauter-Schwab (Duffy)
rule for touching ones. `measure` is s for regular pairs and the closeness for
touching ones.
"""
struct NearCorrectionStaticPair
    test_index::Int
    trial_index::Int
    transform::Int
    kind::Int
    tier::Int
    rule_order::Int
    measure::Float64
    orientation::NTuple{5,Int}
end

struct NearCorrectionStaticSelection
    transforms::Vector{SymmetryTransform}
    pairs::Vector{NearCorrectionStaticPair}
    separation::Float64
    singular_closeness::Float64
    tier1_separation::Float64
    tier1_closeness::Float64
    band_tensor_split::Float64
end

const NEAR_STATIC_BAND_TENSOR_CLOSE = 16
const NEAR_STATIC_BAND_TENSOR_FAR = 8
const NEAR_STATIC_BAND_DUFFY = 12

"""Pair counts of a static selection, by tier and kind, for diagnostics."""
function near_correction_static_counts(selection::NearCorrectionStaticSelection)
    counts = Dict{String,Int}(
        "total" => length(selection.pairs),
        "tier1_regular" => 0, "tier1_singular" => 0,
        "band_regular" => 0, "band_singular" => 0,
        "image" => 0,
    )
    for pair in selection.pairs
        tier = pair.tier == NEAR_STATIC_TIER_EXACT ? "tier1" : "band"
        kind = pair.kind == NEAR_STATIC_KIND_REGULAR ? "regular" : "singular"
        counts["$(tier)_$(kind)"] += 1
        pair.transform == 1 || (counts["image"] += 1)
    end
    return counts
end

function _near_static_closest_point_on_triangle(p::SVector{3,T}, a::SVector{3,T}, b::SVector{3,T}, c::SVector{3,T}) where {T}
    # Ericson, Real-Time Collision Detection, 5.1.5.
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = dot(ab, ap)
    d2 = dot(ac, ap)
    (d1 <= 0 && d2 <= 0) && return a
    bp = p - b
    d3 = dot(ab, bp)
    d4 = dot(ac, bp)
    (d3 >= 0 && d4 <= d3) && return b
    vc = d1 * d4 - d3 * d2
    (vc <= 0 && d1 >= 0 && d3 <= 0) && return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5 = dot(ab, cp)
    d6 = dot(ac, cp)
    (d6 >= 0 && d5 <= d6) && return c
    vb = d5 * d2 - d1 * d6
    (vb <= 0 && d2 >= 0 && d6 <= 0) && return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) &&
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denominator = inv(va + vb + vc)
    return a + (vb * denominator) * ab + (vc * denominator) * ac
end

function _near_static_closest_points_on_segments(p1::SVector{3,T}, q1::SVector{3,T}, p2::SVector{3,T}, q2::SVector{3,T}) where {T}
    # Ericson 5.1.9: the closest points of segments p1q1 and p2q2.
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = dot(d1, d1)
    e = dot(d2, d2)
    f = dot(d2, r)
    c = dot(d1, r)
    b = dot(d1, d2)
    denominator = a * e - b * b
    s = denominator > T(1e-30) * a * e ? clamp((b * f - c * e) / denominator, zero(T), one(T)) : zero(T)
    t = (b * s + f) / e
    if t < 0
        t = zero(T)
        s = clamp(-c / a, zero(T), one(T))
    elseif t > 1
        t = one(T)
        s = clamp((b - c) / a, zero(T), one(T))
    end
    return p1 + s * d1, p2 + t * d2
end

# The point where segment pq crosses triangle (a, b, c), or nothing.
function _near_static_segment_crossing(p::SVector{3,T}, q::SVector{3,T}, a::SVector{3,T}, b::SVector{3,T}, c::SVector{3,T}) where {T}
    normal = cross(b - a, c - a)
    dp = dot(p - a, normal)
    dq = dot(q - a, normal)
    if (dp > 0 && dq > 0) || (dp < 0 && dq < 0) || dp == dq
        return nothing
    end
    x = p + (dp / (dp - dq)) * (q - p)
    # Inside test by the signs of the sub-triangle normals.
    s1 = dot(cross(b - a, x - a), normal)
    s2 = dot(cross(c - b, x - b), normal)
    s3 = dot(cross(a - c, x - c), normal)
    return (s1 >= 0 && s2 >= 0 && s3 >= 0) ? x : nothing
end

"""Exact distance between segment pq and triangle (a, b, c): zero if it crosses the face,
else the least of its ends against the face and of the segment against each edge."""
function _near_static_segment_triangle_distance(p::SVector{3,T}, q::SVector{3,T}, a::SVector{3,T}, b::SVector{3,T}, c::SVector{3,T}) where {T}
    _near_static_segment_crossing(p, q, a, b, c) === nothing || return zero(T)
    distance = min(norm(p - _near_static_closest_point_on_triangle(p, a, b, c)),
                   norm(q - _near_static_closest_point_on_triangle(q, a, b, c)))
    for (u, v) in ((a, b), (b, c), (c, a))
        x, y = _near_static_closest_points_on_segments(p, q, u, v)
        distance = min(distance, norm(x - y))
    end
    return distance
end

"""Exact distance between two triangles and a closest point on each.

The minimum is attained at a vertex of one triangle against the other, or
between two edges; triangles that cross (an edge through the other face,
which a valid boundary mesh excludes) are at distance zero.
"""
function near_correction_triangle_distance(A::NTuple{3,SVector{3,T}}, B::NTuple{3,SVector{3,T}}) where {T}
    for (P, Q) in ((A, B), (B, A)), i in 1:3
        x = _near_static_segment_crossing(P[i], P[mod1(i + 1, 3)], Q...)
        x === nothing && continue
        return (distance=zero(T), test_point=x, trial_point=x)
    end
    best = T(Inf)
    point_a = A[1]
    point_b = B[1]
    for i in 1:3
        candidate = _near_static_closest_point_on_triangle(A[i], B[1], B[2], B[3])
        distance = norm(A[i] - candidate)
        distance < best && ((best, point_a, point_b) = (distance, A[i], candidate))
        candidate = _near_static_closest_point_on_triangle(B[i], A[1], A[2], A[3])
        distance = norm(B[i] - candidate)
        distance < best && ((best, point_a, point_b) = (distance, candidate, B[i]))
    end
    for i in 1:3, j in 1:3
        ca, cb = _near_static_closest_points_on_segments(A[i], A[mod1(i + 1, 3)], B[j], B[mod1(j + 1, 3)])
        distance = norm(ca - cb)
        distance < best && ((best, point_a, point_b) = (distance, ca, cb))
    end
    return (distance=best, test_point=point_a, trial_point=point_b)
end

_near_static_diameter(v) = max(norm(v[2] - v[1]), norm(v[3] - v[2]), norm(v[1] - v[3]))

function _near_static_inverse_aspect(v)
    diameter = _near_static_diameter(v)
    return norm(cross(v[2] - v[1], v[3] - v[1])) / (diameter * diameter)
end

"""Closeness of a touching pair (see the section comment)."""
function near_correction_pair_closeness(
    test_vertices::NTuple{3,SVector{3,T}},
    trial_vertices::NTuple{3,SVector{3,T}},
    test_shared::NTuple{3,Bool},
    trial_shared::NTuple{3,Bool},
) where {T}
    diameter = max(_near_static_diameter(test_vertices), _near_static_diameter(trial_vertices))
    closeness = min(_near_static_inverse_aspect(test_vertices), _near_static_inverse_aspect(trial_vertices))
    for v in 1:3
        if !test_shared[v]
            p = _near_static_closest_point_on_triangle(test_vertices[v], trial_vertices...)
            closeness = min(closeness, norm(test_vertices[v] - p) / diameter)
        end
        if !trial_shared[v]
            p = _near_static_closest_point_on_triangle(trial_vertices[v], test_vertices...)
            closeness = min(closeness, norm(trial_vertices[v] - p) / diameter)
        end
    end
    return Float64(closeness)
end

# Folds and right-angle skew: touching pairs that closeness passes into the band
# although Duffy 12 does not resolve them to 1e-4 (a synthetic probe of 377
# touching pairs, besides the golden set; docs/near-correction-static.md).
#  - A vertex contact folds when either face's far edge (the edge opposite the
#    shared vertex) comes close to the other face: the faces' interiors then
#    approach each other along the whole fold although no free vertex does.
#    Its fold distance, over the larger diameter, joins tier 1 below
#    tier1_closeness, as closeness does.
#  - An edge contact folds when its faces open less than a right angle (a fin
#    or a sharp fold): near the shared edge they are then closer to each other
#    than to the edge. At a right angle (a wall's cap) only skewed pairs, of
#    closeness below NEAR_STATIC_RIGHT_ANGLE_SKEW, need tier 1.
# Neither test adds pairs to P; both only move band pairs to tier 1.
const NEAR_STATIC_RIGHT_ANGLE_SKEW = 0.2
# cos(opening) within this of zero counts as a right angle (about 0.06 degrees).
const NEAR_STATIC_RIGHT_ANGLE_TOLERANCE = 1.0e-3

"""Far-edge fold distance of a vertex contact over the larger diameter (Inf for other contacts)."""
function near_correction_pair_fold_distance(
    test_vertices::NTuple{3,SVector{3,T}},
    trial_vertices::NTuple{3,SVector{3,T}},
    test_shared::NTuple{3,Bool},
    trial_shared::NTuple{3,Bool},
) where {T}
    (count(test_shared) == 1 && count(trial_shared) == 1) || return Inf
    diameter = max(_near_static_diameter(test_vertices), _near_static_diameter(trial_vertices))
    fold = T(Inf)
    for (own, other, shared) in ((test_vertices, trial_vertices, test_shared), (trial_vertices, test_vertices, trial_shared))
        apex = findfirst(shared)
        fold = min(fold, _near_static_segment_triangle_distance(own[mod1(apex + 1, 3)], own[mod1(apex + 2, 3)], other...))
    end
    return Float64(fold / diameter)
end

"""Cosine of an edge contact's opening angle (1 folded flat, 0 a right angle, -1 coplanar); NaN otherwise.

The angle between the two faces' half-planes about the shared edge: between
the components, perpendicular to the edge, of each face's free vertex.
"""
function near_correction_pair_opening_cosine(
    test_vertices::NTuple{3,SVector{3,T}},
    trial_vertices::NTuple{3,SVector{3,T}},
    test_shared::NTuple{3,Bool},
    trial_shared::NTuple{3,Bool},
) where {T}
    (count(test_shared) == 2 && count(trial_shared) == 2) || return NaN
    first_shared = findfirst(test_shared)
    second_shared = findlast(test_shared)
    origin = SVector{3,Float64}(test_vertices[first_shared])
    edge = normalize(SVector{3,Float64}(test_vertices[second_shared]) - origin)
    test_free = SVector{3,Float64}(test_vertices[findfirst(!, test_shared)]) - origin
    trial_free = SVector{3,Float64}(trial_vertices[findfirst(!, trial_shared)]) - origin
    a = test_free - dot(test_free, edge) * edge
    b = trial_free - dot(trial_free, edge) * edge
    return clamp(dot(a, b) / (norm(a) * norm(b)), -1.0, 1.0)
end

"""Whether a band touching pair folds (see the comment above) and so belongs in tier 1."""
function _near_static_folded(test, trial, test_shared, trial_shared, kind::Int, closeness::Float64, selection)
    if kind == NEAR_STATIC_KIND_VERTEX
        return near_correction_pair_fold_distance(test, trial, test_shared, trial_shared) < selection.tier1_closeness
    elseif kind == NEAR_STATIC_KIND_EDGE
        opening = near_correction_pair_opening_cosine(test, trial, test_shared, trial_shared)
        return opening > NEAR_STATIC_RIGHT_ANGLE_TOLERANCE ||
            (opening > -NEAR_STATIC_RIGHT_ANGLE_TOLERANCE && closeness < NEAR_STATIC_RIGHT_ANGLE_SKEW)
    end
    return false
end

function _near_static_kind(info)
    info.kind == :coincident && return NEAR_STATIC_KIND_COINCIDENT
    info.kind == :edge_adjacent && return NEAR_STATIC_KIND_EDGE
    info.kind == :vertex_adjacent && return NEAR_STATIC_KIND_VERTEX
    return NEAR_STATIC_KIND_REGULAR
end

_near_static_shared_flags(indices) = (1 in indices, 2 in indices, 3 in indices)

"""The adjacency description `rule_for_singular_orientation!` takes, from a stored key."""
function near_correction_static_adjacency(pair::NearCorrectionStaticPair)
    key = pair.orientation
    pair.kind == NEAR_STATIC_KIND_COINCIDENT &&
        return (kind=:coincident, test_vertices=(1, 2, 3), trial_vertices=(1, 2, 3))
    pair.kind == NEAR_STATIC_KIND_EDGE &&
        return (kind=:edge_adjacent, test_vertices=(key[2], key[3]), trial_vertices=(key[4], key[5]))
    pair.kind == NEAR_STATIC_KIND_VERTEX &&
        return (kind=:vertex_adjacent, test_vertices=(key[2],), trial_vertices=(key[4],))
    return (kind=:regular, test_vertices=(), trial_vertices=())
end

"""Classify one pair of the static scheme by the thresholds of `selection`.

`info` is the pair's adjacency (`adjacency_info` for the identity,
`geometric_adjacency_info` for an image or loose geometry). Returns nothing
outside P, else (kind, tier, rule_order, measure, orientation).
"""
function near_correction_static_classify(test, trial, info, selection::NearCorrectionStaticSelection)
    kind = _near_static_kind(info)
    if kind == NEAR_STATIC_KIND_REGULAR
        dmax = max(_near_static_diameter(test), _near_static_diameter(trial))
        measure = Float64(near_correction_triangle_distance(test, trial).distance / dmax)
        measure < selection.separation || return nothing
        tier = measure < selection.tier1_separation ? NEAR_STATIC_TIER_EXACT : NEAR_STATIC_TIER_BAND
        order = tier == NEAR_STATIC_TIER_EXACT ? 0 :
            measure < selection.band_tensor_split ? NEAR_STATIC_BAND_TENSOR_CLOSE : NEAR_STATIC_BAND_TENSOR_FAR
        return (kind=kind, tier=tier, rule_order=order, measure=measure, orientation=(0, 0, 0, 0, 0))
    end
    test_shared = _near_static_shared_flags(info.test_vertices)
    trial_shared = _near_static_shared_flags(info.trial_vertices)
    measure = near_correction_pair_closeness(test, trial, test_shared, trial_shared)
    measure < selection.singular_closeness || return nothing
    tier = measure < selection.tier1_closeness ||
        _near_static_folded(test, trial, test_shared, trial_shared, kind, measure, selection) ?
        NEAR_STATIC_TIER_EXACT : NEAR_STATIC_TIER_BAND
    order = tier == NEAR_STATIC_TIER_EXACT ? 0 : NEAR_STATIC_BAND_DUFFY
    return (kind=kind, tier=tier, rule_order=order, measure=measure, orientation=singular_orientation_key(info))
end

"""Select the static scheme's two-tier pair set P.

Non-adjacent pairs (including mirror images) with s < `separation` and
touching pairs (coincident, edge, vertex, and touching images) with closeness
< `singular_closeness` are selected. Tier 1 takes s < `tier1_separation`,
closeness < `tier1_closeness`, and the touching pairs that fold (a vertex
contact's far edge within `tier1_closeness`, an edge contact opening below a
right angle, or at one with closeness below 0.2); the rest of P is the band, integrated with
tensor 16 below `band_tensor_split` (default 0.25, clamped into the band),
tensor 8 above it and Duffy 12 for
touching pairs (rules validated at 1e-4 per block against a float64
reference). Ordered pairs:
(i, j) and (j, i) are both listed. Spatial buckets bound the search; the
candidate test (centroid distance minus both radii below `separation` times
the larger diameter) is implied by the true-distance criterion, so no pair is
missed.
"""
function near_correction_static_selection(
    mesh::BoundaryMesh{T},
    symmetry_mode;
    separation::Real=0.5,
    singular_closeness::Real=0.3,
    tier1_separation::Real=0.1,
    tier1_closeness::Real=0.15,
    band_tensor_split::Union{Nothing,Real}=nothing,
    image_tolerance::Real=1e-8,
) where {T<:AbstractFloat}
    for (name, value) in (("separation", separation), ("singular_closeness", singular_closeness),
                          ("tier1_separation", tier1_separation), ("tier1_closeness", tier1_closeness))
        isfinite(value) && value >= 0 || error("near_correction_static_selection: $(name) must be finite and non-negative.")
    end
    tier1_separation <= separation || error("near_correction_static_selection: tier1_separation must not exceed separation.")
    tier1_closeness <= singular_closeness ||
        error("near_correction_static_selection: tier1_closeness must not exceed singular_closeness.")
    # Unset, the split between the tensor 16 and tensor 8 bands is 0.25,
    # clamped into the band; a value the caller passes must lie in it.
    if band_tensor_split === nothing
        band_tensor_split = clamp(0.25, tier1_separation, max(separation, tier1_separation))
    else
        isfinite(band_tensor_split) && tier1_separation <= band_tensor_split <= max(separation, tier1_separation) ||
            error("near_correction_static_selection: band_tensor_split must lie between tier1_separation and separation.")
    end
    mode = normalized_symmetry_mode(symmetry_mode)
    transforms = SymmetryTransform[symmetry_transforms(mode; include_identity=true)...]
    face_count = length(mesh.faces)
    pairs = NearCorrectionStaticPair[]
    selection = NearCorrectionStaticSelection(
        transforms, pairs, Float64(separation), Float64(singular_closeness),
        Float64(tier1_separation), Float64(tier1_closeness), Float64(band_tensor_split),
    )
    face_count == 0 && return selection
    (separation > 0 || singular_closeness > 0) || return selection

    vertices = [(SVector{3,Float64}(v[1]), SVector{3,Float64}(v[2]), SVector{3,Float64}(v[3])) for v in mesh.face_vertices]
    centroids = [(v[1] + v[2] + v[3]) / 3 for v in vertices]
    radii = [maximum(norm(p - centroids[i]) for p in vertices[i]) for i in 1:face_count]
    diameters = [_near_static_diameter(v) for v in vertices]
    reach = Float64(separation) * maximum(diameters)
    cell = 2 * maximum(radii) + reach
    cell > 0 || return selection

    for (transform_index, transform) in enumerate(transforms)
        identity = transform_index == 1
        trial_vertices = identity ? vertices : [reflect_vertices(transform, v) for v in vertices]
        trial_centroids = identity ? centroids : [reflect_point(transform, c) for c in centroids]
        _near_correction_bucket_pairs(centroids, trial_centroids, cell) do i, j
            dmax = max(diameters[i], diameters[j])
            norm(centroids[i] - trial_centroids[j]) - radii[i] - radii[j] <= separation * dmax || return
            info = identity ? adjacency_info(mesh.faces[i], mesh.faces[j]) :
                geometric_adjacency_info(vertices[i], trial_vertices[j]; tolerance=Float64(image_tolerance))
            class = near_correction_static_classify(vertices[i], trial_vertices[j], info, selection)
            class === nothing && return
            push!(pairs, NearCorrectionStaticPair(
                i, j, transform_index, class.kind, class.tier, class.rule_order, class.measure, class.orientation,
            ))
        end
    end
    sort!(pairs; by=pair -> (pair.transform, pair.test_index, pair.trial_index))
    return selection
end
