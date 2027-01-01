# A horn mouth in an infinite baffle.
#
# The mesh is the closed cavity: horn walls, driver and a flat aperture across
# the mouth, with every normal pointing into the cavity. The cavity satisfies
# the usual boundary equation, (lhs) p = R q. In front of the baffle the
# Rayleigh integral holds, so on the aperture
#
#   p = 2 V q,   V the single layer over the aperture,
#
# with q = dp/dn along the cavity-inward normal. Testing it with one constant
# per aperture panel and solving for q gives q = W p, and the cavity equation
# becomes (lhs - R_aperture W) p = R q_driver. The solve stays as large as the
# free-standing one. Symmetry planes reflect the aperture as they do the walls.

const _BEAT_CPU_BAFFLE_RULE_ORDER = 4

"""
    validate_baffle_aperture(mesh, aperture, symmetry_mode=:off)

Check that `aperture` is one flat patch with a consistent normal, that the rest
of the mesh lies behind it, and that the cavity is closed apart from edges on
symmetry planes, whose reflections must stay in the aperture's plane. Returns the
patch's centre and cavity-inward normal, and the distance that counts as on it.
"""
function validate_baffle_aperture(mesh::BoundaryMesh{T}, aperture, symmetry_mode=:off) where {T<:AbstractFloat}
    isempty(aperture) && error("The baffle aperture has no elements.")
    normalized_mode = normalized_symmetry_mode(symmetry_mode)
    has_ground_plane(normalized_mode) && error("An infinite baffle cannot be combined with a ground plane.")
    is_aperture = falses(length(mesh.faces))
    is_aperture[aperture] .= true
    weighted = sum(Float64.(mesh.normals[e]) .* Float64(mesh.areas[e]) for e in aperture)
    normal = weighted / norm(weighted)
    all(e -> dot(Float64.(mesh.normals[e]), normal) > 1 - 1e-5, aperture) ||
        error("The baffle aperture must be flat, with one consistent normal.")
    area = sum(Float64(mesh.areas[e]) for e in aperture)
    center = sum(sum(Float64.(v) for v in mesh.face_vertices[e]) / 3 * Float64(mesh.areas[e]) for e in aperture) / area
    points = [Float64.(v) for vertices in mesh.face_vertices for v in vertices]
    extent = maximum(reduce((a, b) -> max.(a, b), points) - reduce((a, b) -> min.(a, b), points))
    tolerance = 1e-5 * extent
    depth(e) = extrema(dot(Float64.(v) - center, normal) for v in mesh.face_vertices[e])
    all(e -> maximum(abs, depth(e)) <= tolerance, aperture) || error("The baffle aperture must lie in one plane.")
    rest = findall(!, is_aperture)
    isempty(rest) && error("The baffle aperture must close a cavity.")
    all(e -> first(depth(e)) >= -tolerance, rest) || error(
        "The cavity must lie behind the aperture: its normals must point into the cavity, and no wall may pass in front.",
    )
    any(e -> last(depth(e)) <= tolerance, rest) &&
        error("Some walls lie in the aperture's plane; the aperture must cover the whole mouth.")

    images = collect(symmetry_image_transforms(normalized_mode))
    for transform in images
        dot(reflect_normal(transform, normal), normal) > 1 - 1e-5 && abs(dot(reflect_point(transform, center) - center, normal)) <= tolerance || error(
            "The baffle aperture and its reflections must lie in one plane; it must be perpendicular to every symmetry plane.",
        )
    end
    on_plane(a, b) = any(t -> all(v -> norm(reflect_point(t, v) - v) <= tolerance, (mesh.vertices[a], mesh.vertices[b])), images)
    uses = Dict{Tuple{Int,Int},Int}()
    for (a, b, c) in mesh.faces, (first_vertex, last_vertex) in ((a, b), (b, c), (c, a))
        edge = minmax(first_vertex, last_vertex)
        # Consistent winding uses each shared edge once in either direction.
        uses[edge] = get(uses, edge, 0) + (first_vertex < last_vertex ? 1 : 16)
    end
    for ((a, b), use) in uses
        use == 17 || (use in (1, 16) && on_plane(a, b)) || error(
            "The baffled cavity must be closed with consistent normals; check the edge between vertices $a and $b.",
        )
    end
    return (center=center, normal=normal, tolerance=tolerance)
end

# Integral of the single layer over every pair of aperture elements, images included.
function _beat_cpu_aperture_single_layer(
    mesh::BoundaryMesh{T}, elements::Vector{BeatCpuElementData{T}}, aperture, k::T, singular_order::Int, image_transforms;
    large_panels=nothing,
) where {T<:AbstractFloat}
    equation = BeatCpuPressureEquation{T,false}(zero(T))
    # Four by four points per element: the mouth usually has the largest panels.
    # Under a large-panel plan the mouth's largest panel sets both orders.
    order = _BEAT_CPU_BAFFLE_RULE_ORDER
    if large_panels !== nothing
        # k is signed: negative under exp(+i omega t).
        kh = abs(Float64(k)) * maximum(large_panels.rules.max_edges[e] for e in aperture)
        order = max(order, large_panel_regular_order(kh))
        singular_order = large_panel_singular_order(kh, singular_order)
    end
    quadrature = _beat_cpu_element_quadrature(elements[aperture], collapsed_triangle_rule(T, order, _ -> order))
    count = length(aperture)
    layer = zeros(Complex{T}, count, count)
    position = Dict(element => i for (i, element) in enumerate(aperture))
    for transform in (nothing, image_transforms...)
        direct = transform === nothing
        trial = direct ? elements : _beat_cpu_reflect_element_data(elements, transform)
        trial_quadrature = direct ? quadrature : _beat_cpu_reflect_regular_quadrature_data(quadrature, transform)
        cache = direct ? build_singular_correction_cache(mesh, singular_order, aperture) :
            _beat_cpu_image_singular_cache(mesh, singular_order, aperture, transform)
        Threads.@threads for i in 1:count
            test = elements[aperture[i]]
            touching = Set{Int}()
            # The right-hand block is -S against each vertex function; they add up to one.
            for pair in cache.pairs_by_test[aperture[i]]
                j = get(position, pair.trial_index, 0)
                j == 0 && continue
                push!(touching, j)
                rule = cache.rules[pair.rule_index]
                other = trial[pair.trial_index]
                _, block = _beat_cpu_bm_pair_blocks(
                    test.vertices, other.vertices, test.normal, other.normal, test.curls, other.curls,
                    pair.normal_product, pair.jac_scale, k, equation, rule.test_points, rule.trial_points, rule.weights,
                )
                layer[i, j] -= sum(block)
            end
            for j in 1:count
                j in touching && continue
                layer[i, j] += 4 * test.area * trial[aperture[j]].area *
                    _beat_cpu_green_sum(quadrature[i], trial_quadrature[j], k)
            end
        end
    end
    return layer
end

function _beat_cpu_green_sum(test_quad, trial_quad, k::T) where {T<:AbstractFloat}
    total = zero(Complex{T})
    @inbounds for t in eachindex(test_quad.weights), s in eachindex(trial_quad.weights)
        radius = norm(trial_quad.points[s] - test_quad.points[t])
        total += _beat_cpu_green(radius, inv(radius), k) * (test_quad.weights[t] * trial_quad.weights[s])
    end
    return total
end

# W in q = W p: one row per aperture element.
function _beat_cpu_aperture_flux(layer::Matrix{Complex{T}}, elements, aperture, p1_count::Int) where {T<:AbstractFloat}
    pressure_integral = zeros(Complex{T}, length(aperture), p1_count)
    for (i, element) in enumerate(aperture), dof in elements[element].p1_dofs
        pressure_integral[i, dof] += elements[element].area / 3
    end
    # Only the mouth's vertices have a column.
    used = sort!(unique(dof for element in aperture for dof in elements[element].p1_dofs))
    flux = zeros(Complex{T}, length(aperture), p1_count)
    flux[:, used] = (2 .* layer) \ pressure_integral[:, used]
    return flux, used
end

"""
    evaluate_baffle_field_cpu(points, mesh, aperture, frame, q_neumann, k, cache; kernel=:simd)

Pressure in front of the baffle, `2 V q` over the aperture, and zero behind it,
the horn's inside included. Like every surface field evaluation it uses a fixed
rule, so points within about a panel of the aperture are inaccurate. `frame` is what `validate_baffle_aperture` returned.
"""
function evaluate_baffle_field_cpu(points, mesh::BoundaryMesh{T}, aperture, frame, q_neumann, k::T, cache; kernel::Symbol=:simd) where {T<:AbstractFloat}
    source = zeros(Complex{T}, length(mesh.faces))
    source[aperture] .= -2 .* q_neumann[aperture]
    field = evaluate_galerkin_field_cpu(points, mesh, zeros(Complex{T}, length(mesh.vertices)), source, k, cache; kernel)
    for (i, point) in enumerate(points)
        position = SVector{3,Float64}(point...)
        on_baffle = max(frame.tolerance, 8 * eps(T) * norm(position))
        dot(position - frame.center, frame.normal) <= on_baffle || (field[i] = 0)
    end
    return field
end
