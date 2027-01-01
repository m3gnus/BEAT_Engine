# What the right-hand operator R acts on, where (lhs) p = R q.
#
# With prescribed velocities only, q is a matrix with one column per drive and
# the kernels add R q to the right-hand side as they go. Two boundary conditions
# need R itself:
#
#   absorbing walls  dp/dn = ratio * p on some panels, so R applied to
#                    ratio times the panel's mean pressure moves to the left;
#   an aperture      whose normal derivative is unknown, so R's column for each
#                    aperture panel is kept.
#
# BeatCpuPanelSources carries all three and stands in for q. Every pass hands q
# through to the three functions below, so formulations, symmetry images, large
# panels and far pairs all work with it.

struct BeatCpuPanelSources{T<:AbstractFloat} <: AbstractMatrix{Complex{T}}
    drives::Matrix{Complex{T}}
    # Per DP0 dof, a third of dp/dn / p: a panel's mean pressure is the mean of
    # its three vertex pressures.
    wall::Vector{Complex{T}}
    # Per DP0 dof, its column after the drives, or 0.
    column::Vector{Int}
    column_count::Int
end

Base.size(sources::BeatCpuPanelSources) = (size(sources.drives, 1), size(sources.drives, 2) + sources.column_count)
function Base.getindex(sources::BeatCpuPanelSources{T}, dof::Int, drive::Int) where {T}
    drives = size(sources.drives, 2)
    drive <= drives && return sources.drives[dof, drive]
    return Complex{T}(sources.column[dof] == drive - drives)
end

"""
    BeatCpuPanelSources(drives, dp0_space, wall_ratio, aperture)

`wall_ratio` holds dp/dn / p per element (zero where the velocity is
prescribed) and `aperture` lists the elements with unknown dp/dn. Either may be
`nothing`.
"""
function BeatCpuPanelSources(drives::Matrix{Complex{T}}, dp0_space::DP0Space, wall_ratio, aperture) where {T<:AbstractFloat}
    count = dp0_space.global_dof_count
    wall = zeros(Complex{T}, count)
    column = zeros(Int, count)
    if wall_ratio !== nothing
        length(wall_ratio) == length(dp0_space.local_to_global) || error("Wall ratios need one value per element.")
        for (element, ratio) in enumerate(wall_ratio)
            isfinite(ratio) || error("Wall ratios must be finite.")
            wall[dp0_space.local_to_global[element]] = Complex{T}(ratio) / 3
        end
    end
    for (position, element) in enumerate(something(aperture, Int[]))
        dof = dp0_space.local_to_global[element]
        iszero(wall[dof]) && all(iszero, view(drives, dof, :)) && column[dof] == 0 || error(
            "Aperture element $element also has a wall ratio or a prescribed velocity, or is listed twice.",
        )
        column[dof] = position
    end
    return BeatCpuPanelSources{T}(drives, wall, column, length(something(aperture, Int[])))
end

# Sources that keep every column of R and apply it to nothing: the right-hand
# side of a pass is then R itself, one column per DP0 dof.
function _beat_cpu_operator_sources(::Type{T}, dp0_space::DP0Space) where {T<:AbstractFloat}
    count = dp0_space.global_dof_count
    return BeatCpuPanelSources{T}(zeros(Complex{T}, count, 0), zeros(Complex{T}, count), collect(1:count), count)
end

# Whether a block of trial elements needs the right-hand operator at all.
@inline function _beat_cpu_block_driven(q_neumann, dp0_dofs, off::Int, m::Int)
    driven = false
    @inbounds for drive in axes(q_neumann, 2), j in 1:m
        driven |= !iszero(q_neumann[dp0_dofs[off + j], drive])
    end
    return driven
end

@inline function _beat_cpu_block_driven(sources::BeatCpuPanelSources, dp0_dofs, off::Int, m::Int)
    driven = _beat_cpu_block_driven(sources.drives, dp0_dofs, off, m)
    @inbounds for j in 1:m
        dof = dp0_dofs[off + j]
        driven |= !iszero(sources.wall[dof]) | (sources.column[dof] != 0)
    end
    return driven
end

# Add a block's right-hand operator, `rre + i rim` per trial element and row.
@inline function _beat_cpu_add_block_sources!(
    rhs, q_neumann, rre::Matrix{T}, rim::Matrix{T}, lre, lim, jac, dp0_dofs, rows, off::Int, m::Int,
) where {T<:AbstractFloat}
    # Each right-hand entry is a sum over the block, written once.
    @inbounds for row in 1:3
        grow = rows[row]
        for drive in axes(q_neumann, 2)
            total = zero(Complex{T})
            for j in 1:m
                jac[j] == zero(T) && continue
                total += Complex{T}(rre[j, row], rim[j, row]) * q_neumann[dp0_dofs[off + j], drive]
            end
            rhs[grow, drive] += total
        end
    end
    return nothing
end

@inline function _beat_cpu_add_block_sources!(
    rhs, sources::BeatCpuPanelSources{T}, rre::Matrix{T}, rim::Matrix{T}, lre, lim, jac, dp0_dofs, rows, off::Int, m::Int,
) where {T<:AbstractFloat}
    _beat_cpu_add_block_sources!(rhs, sources.drives, rre, rim, lre, lim, jac, dp0_dofs, rows, off, m)
    drives = size(sources.drives, 2)
    @inbounds for j in 1:m
        jac[j] == zero(T) && continue
        dof = dp0_dofs[off + j]
        wall = sources.wall[dof]
        column = sources.column[dof]
        for row in 1:3
            value = Complex{T}(rre[j, row], rim[j, row])
            column == 0 || (rhs[rows[row], drives + column] += value)
            iszero(wall) && continue
            moved = value * wall
            for col in 1:3
                lre[j, row + 3 * (col - 1)] -= real(moved)
                lim[j, row + 3 * (col - 1)] -= imag(moved)
            end
        end
    end
    return nothing
end

# The scalar and touching-pair scatter.
function _beat_cpu_bm_scatter!(
    lhs, rhs, sources::BeatCpuPanelSources, test_p1_dofs::NTuple{3,Int}, trial_p1_dofs::NTuple{3,Int},
    dp0_dof::Int, lhs_block, rhs_block, sign::Val{subtract},
) where {subtract}
    _beat_cpu_bm_scatter!(lhs, rhs, sources.drives, test_p1_dofs, trial_p1_dofs, dp0_dof, lhs_block, rhs_block, sign)
    wall = sources.wall[dp0_dof]
    column = sources.column[dp0_dof]
    drives = size(sources.drives, 2)
    @inbounds for row in 1:3
        value = subtract ? -rhs_block[row] : rhs_block[row]
        column == 0 || (rhs[test_p1_dofs[row], drives + column] += value)
        iszero(wall) && continue
        for col in 1:3
            lhs[test_p1_dofs[row], trial_p1_dofs[col]] -= value * wall
        end
    end
    return nothing
end

# The identity part of R, `coefficient * identity`.
_beat_cpu_add_identity_sources!(lhs, rhs, q_neumann, identity, coefficient, p1_space, dp0_space) =
    (rhs .+= (eltype(rhs).(identity) * q_neumann) .* coefficient; nothing)

function _beat_cpu_add_identity_sources!(lhs, rhs, sources::BeatCpuPanelSources, identity, coefficient, p1_space, dp0_space)
    drives = size(sources.drives, 2)
    _beat_cpu_add_identity_sources!(lhs, view(rhs, :, 1:drives), sources.drives, identity, coefficient, p1_space, dp0_space)
    for (element, dof) in enumerate(dp0_space.local_to_global)
        column = sources.column[dof]
        column == 0 || (view(rhs, :, drives + column) .+= coefficient .* view(identity, :, dof))
        wall = sources.wall[dof]
        iszero(wall) && continue
        for p1_dof in p1_space.local_to_global[element]
            view(lhs, :, p1_dof) .-= (coefficient * wall) .* view(identity, :, dof)
        end
    end
    return nothing
end

# Both identity terms without the dense identity matrices, which on large meshes
# cost more memory than the system itself. `row_weights` are the symmetry weights
# those matrices would carry.
function _beat_cpu_add_face_identities!(
    lhs, rhs, sources, mesh::BoundaryMesh{T}, rule, row_weights, coefficient::Complex{T}, p1_space, dp0_space,
) where {T}
    mass = l2_identity_element_matrix(one(T), :p1, :p1, rule)
    flux = l2_identity_element_matrix(one(T), :p1, :dp0, rule)
    for (element, nodes) in enumerate(p1_space.local_to_global)
        dof = dp0_space.local_to_global[element]
        wall = sources isa BeatCpuPanelSources ? sources.wall[dof] : zero(Complex{T})
        for (i, row) in enumerate(nodes)
            scale = row_weights[row] * mesh.areas[element]
            value = coefficient * (scale * flux[i, 1])
            for drive in axes(rhs, 2)
                rhs[row, drive] += value * sources[dof, drive]
            end
            for (j, column) in enumerate(nodes)
                lhs[row, column] += scale * mass[i, j] / 2 - value * wall
            end
        end
    end
    return nothing
end

"""
    beat_cpu_total_neumann(system, pressure, q_neumann, p1_space, dp0_space, wall_ratio=nothing)

dp/dn on every panel for solved `pressure` columns: the prescribed part, plus
the wall and aperture parts that follow from the pressure.
"""
function beat_cpu_total_neumann(system, pressure::AbstractMatrix{Complex{T}}, q_neumann, p1_space, dp0_space, wall_ratio=nothing) where {T}
    total = Complex{T}.(q_neumann)
    wall_ratio === nothing || for (element, ratio) in enumerate(wall_ratio)
        iszero(ratio) && continue
        dof = dp0_space.local_to_global[element]
        for drive in axes(pressure, 2)
            total[dof, drive] += Complex{T}(ratio) * sum(pressure[p, drive] for p in p1_space.local_to_global[element]) / 3
        end
    end
    if system.aperture !== nothing
        flux = system.aperture_flux * pressure
        for (position, element) in enumerate(system.aperture)
            total[dp0_space.local_to_global[element], :] .= view(flux, position, :)
        end
    end
    return total
end
