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
