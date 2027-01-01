# Expects LENGTH, RADIUS and the tags WALL, PISTON and MOUTH in the including module.
# A quarter of a closed tube along z: piston at z = -LENGTH, mouth at z = 0,
# normals into the cavity. Reflecting it gives a full tube with the same panels.
function quarter_tube(::Type{T}; around=4, across=4, rings=range(-LENGTH, 0; length=17), radius=RADIUS) where {T}
    vertices = SVector{3,T}[]
    index = Dict{NTuple{3,Int},Int}()
    function vertex(x, y, z)
        key = round.(Int, (x, y, z) .* 1e7)
        return get!(index, key) do
            push!(vertices, SVector{3,T}(x, y, z))
            length(vertices)
        end
    end
    faces, tags = NTuple{3,Int}[], Int[]
    function triangle(a, b, c, inward, tag)
        a, b, c = vertex(a...), vertex(b...), vertex(c...)
        length(Set((a, b, c))) == 3 || return
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        flip = dot(cross(vb - va, vc - va), SVector{3,T}(inward...)) < 0
        push!(faces, flip ? (a, c, b) : (a, b, c))
        push!(tags, tag)
    end
    # Exact zeros on the symmetry planes.
    direction(i) = i == 0 ? (1.0, 0.0) : i == around ? (0.0, 1.0) : reverse(sincos(pi / 2 * i / around))
    at(r, i, z) = (r * direction(i)[1], r * direction(i)[2], z)
    for i in 1:around
        middle = direction(i) .+ direction(i - 1)
        for (z0, z1) in zip(rings, rings[2:end])
            a, b, c, d = at(radius, i - 1, z0), at(radius, i, z0), at(radius, i, z1), at(radius, i - 1, z1)
            triangle(a, b, c, (-middle[1], -middle[2], 0), WALL)
            triangle(a, c, d, (-middle[1], -middle[2], 0), WALL)
        end
        for (z, inward, tag) in ((first(rings), 1, PISTON), (0.0, -1, MOUTH)), n in 1:across
            r0, r1 = radius * (n - 1) / across, radius * n / across
            triangle(at(r0, i - 1, z), at(r1, i - 1, z), at(r1, i, z), (0, 0, inward), tag)
            triangle(at(r0, i - 1, z), at(r1, i, z), at(r0, i, z), (0, 0, inward), tag)
        end
    end
    return BoundaryMesh(vertices, faces, tags)
end

function reflected_tube(quarter::BoundaryMesh{T}, copies=((1, 1), (1, -1), (-1, 1), (-1, -1))) where {T}
    vertices, faces, tags = SVector{3,T}[], NTuple{3,Int}[], Int[]
    index = Dict{NTuple{3,Int},Int}()
    for (sx, sy) in copies
        mapped = [get!(index, round.(Int, (v[1] * sx, v[2] * sy, v[3]) .* 1e7)) do
            push!(vertices, SVector{3,T}(v[1] * sx, v[2] * sy, v[3]))
            length(vertices)
        end for v in quarter.vertices]
        for (face, tag) in zip(quarter.faces, quarter.physical_tags)
            a, b, c = mapped[face[1]], mapped[face[2]], mapped[face[3]]
            push!(faces, sx * sy > 0 ? (a, b, c) : (a, c, b))
            push!(tags, tag)
        end
    end
    return BoundaryMesh(vertices, faces, tags)
end
