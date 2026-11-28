# Mesh helpers shared by the static near-correction tests (included inside each test module).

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

"""Short-reach pairs of P on panels above the large-panel limit at k = 8 / h.

A pair of P can only hold a large panel when it reaches less than about 2 h,
because the moment cache refuses k * reach > 12 (12 / 6); on a uniform mesh P's
band pairs reach about 2.5 h and refuse first. So this mesh holds the short-reach kinds apart
(0.1 to 0.6 m between groups, s >= 2 across groups): two large faces facing
across 0.05 h (tier 1, separated), a large fin of two faces sharing an edge and
open 8 degrees (tier 1, edge contact), the same facing pair at 0.3 h (below the
limit), a lone large face, and a large face lying 4 degrees off the symmetry
plane `plane` (1 = x, 2 = y) with an edge on it, so that it and its image form
a fold (tier 1, image contact).
"""
function large_panel_pairs_mesh(; h=0.05, plane=1)
    vertices = V3[]
    faces = NTuple{3,Int}[]
    ex, ey, ez = V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)
    function face!(points...)
        append!(vertices, points)
        n = length(vertices)
        push!(faces, (n - 2, n - 1, n))
    end
    triangle(o, u, v, size) = (o, o + size * u, o + size * (u / 2 + sqrt(3) / 2 * v))
    for (origin, size) in ((V3(0.1, 0.1, 0.1), h), (V3(0.4, 0.1, 0.1), 0.3h))
        face!(triangle(origin, ex, ey, size)...)
        face!(reverse(triangle(origin + 0.05size * ez, ex, ey, size))...)
    end
    fin = V3(0.1, 0.4, 0.1)
    append!(vertices, [fin, fin + h * ex, fin + h * (ex / 2 + sqrt(3) / 2 * ey),
        fin + h * (ex / 2 + sqrt(3) / 2 * (cosd(8) * ey + sind(8) * ez))])
    n = length(vertices)
    push!(faces, (n - 3, n - 2, n - 1), (n - 2, n - 3, n))
    face!(triangle(V3(0.4, 0.4, 0.1), ex, ey, h)...)
    # The face on the plane: an edge along z on it, the third vertex 4 degrees off it.
    normal = plane == 1 ? ex : ey
    along = plane == 1 ? ey : ex
    edge = V3(0.0, 0.0, 0.0) + 0.7 * along + 0.1 * ez
    face!(edge, edge + h * ez, edge + h * ez / 2 + sqrt(3) / 2 * h * (cosd(4) * along + sind(4) * normal))
    return BoundaryMesh(vertices, faces, fill(1, length(faces)))
end

"""Write `mesh` as a Gmsh 2.2 file (every face in physical group 1) and return its path."""
function slab_msh_file(mesh)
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
