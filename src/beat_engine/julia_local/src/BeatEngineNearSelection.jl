# Near and singular face-pair selection, shared by every BEAT driver.
#
# The "tensor" scheme (`near_correction_selection`) is the opt-in
# source-request correction: face pairs within a cutoff of combined face
# radii, re-integrated with a higher-order tensor rule. Both drivers include
# this file through BeatEngineCore, so the selection has one owner.

export near_correction_order_for_ratio,
    near_correction_selection,
    near_correction_pairs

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
    face_count = length(mesh.faces)
    trial_centroids = transform === nothing ? mesh.centroids :
        [reflect_point(transform, centroid) for centroid in mesh.centroids]

    # Cell edge equals the largest search radius any pair can ask for, so the
    # 27-cell neighbourhood of a face is guaranteed to hold every candidate.
    cell = cutoff * 2 * maximum(radii)
    buckets = Dict{NTuple{3,Int},Vector{Int}}()
    cell_of(point) = (
        Int(floor(point[1] / cell)),
        Int(floor(point[2] / cell)),
        Int(floor(point[3] / cell)),
    )
    for index in 1:face_count
        push!(get!(() -> Int[], buckets, cell_of(trial_centroids[index])), index)
    end

    pairs = Tuple{Int,Int,Int}[]
    for test_index in 1:face_count
        base = cell_of(mesh.centroids[test_index])
        test_centroid = mesh.centroids[test_index]
        test_radius = radii[test_index]
        for dx in -1:1, dy in -1:1, dz in -1:1
            neighbours = get(buckets, (base[1] + dx, base[2] + dy, base[3] + dz), nothing)
            neighbours === nothing && continue
            for trial_index in neighbours
                transform === nothing && trial_index == test_index && continue
                scale = test_radius + radii[trial_index]
                scale > 0 || continue
                ratio = norm(test_centroid - trial_centroids[trial_index]) / scale
                ratio <= cutoff || continue
                # Coincident and adjacent pairs already carry a Duffy
                # correction; the cache builder drops them either way, but
                # skipping the self-domain ones here keeps the list small.
                transform === nothing &&
                    elements_are_adjacent(mesh.faces[test_index], mesh.faces[trial_index]) &&
                    continue
                push!(pairs, (test_index, trial_index, near_correction_order_for_ratio(ratio, top_order)))
            end
        end
    end
    return isempty(pairs) ? nothing : pairs
end
