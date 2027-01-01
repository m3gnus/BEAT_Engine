# Exterior formulations the fused CPU assembly can form.
#
#   :burton_miller  (0.5 I - D + (i/k) H) p = (-S - (i/k)(K' + 0.5 I)) q
#   :standard       (0.5 I - D) p = -S q
#   :complex_k      the standard equation at k (1 + i shift)
#
# The standard equation needs neither hypersingular nor adjoint operator, so it
# is the cheapest, but it breaks down near the resonances of the enclosed
# volume. A small imaginary part of k moves those resonances off the real axis,
# at the price of a damped surface solution: sound loses 8.7 shift k L dB over a
# length L, so 1.3 dB along a 0.3 m horn at 5.5 kHz with the default shift. The
# field is then evaluated at the real k. Burton-Miller has a unique solution at every real
# frequency.
#
# Every pass takes a `coupling` argument and hands it to the pair kernels
# below it. Burton-Miller passes the complex number i/k; the other two pass a
# BeatCpuPressureEquation, which selects the methods in this file. Symmetry,
# ground images, large panels and far pairs therefore serve all three.

const BEAT_CPU_FORMULATIONS = (:burton_miller, :standard, :complex_k)
const BEAT_CPU_COMPLEX_K_SHIFT = 0.005

struct BeatCpuPressureEquation{T<:AbstractFloat,Damped}
    # Imaginary part of the wavenumber: waves decay as exp(-decay r).
    decay::T
end

"""
    beat_cpu_formulation(name)

The formulation called `name`, as a symbol; an error lists the valid ones.
"""
function beat_cpu_formulation(name)
    formulation = Symbol(lowercase(strip(String(name))))
    formulation in BEAT_CPU_FORMULATIONS || error(
        "BEM formulation must be one of $(join(BEAT_CPU_FORMULATIONS, ", ")); got $(repr(name)).",
    )
    return formulation
end

function _beat_cpu_formulation(formulation::Symbol, k::T, shift::Real) where {T<:AbstractFloat}
    formulation = beat_cpu_formulation(formulation)
    formulation === :burton_miller && return burton_miller_coupling(k)
    formulation === :standard && return BeatCpuPressureEquation{T,false}(zero(T))
    isfinite(shift) && shift > 0 || error("complex_k_shift must be finite and positive; got $shift.")
    decay = T(shift) * abs(k)
    isfinite(decay) && decay > 0 || error("complex_k_shift $shift is out of range for $T.")
    return BeatCpuPressureEquation{T,true}(decay)
end

@inline _beat_cpu_decay(::BeatCpuPressureEquation{T,false}, r::T) where {T} = one(T)
@inline _beat_cpu_decay(equation::BeatCpuPressureEquation{T,true}, r::T) where {T} = _beat_cpu_fast_exp(-equation.decay * r)

# Scalar pair kernels. One point pair gives the weighted -D and -S integrands.
@inline function _beat_cpu_pressure_terms(r_vec, trial_normal, weight::T, k::T, equation::BeatCpuPressureEquation{T}) where {T}
    radius = norm(r_vec)
    radius == zero(T) && return zero(Complex{T}), zero(Complex{T})
    inv_radius = inv(radius)
    weighted_green = _beat_cpu_green(radius, inv_radius, k) * exp(-equation.decay * radius) * weight
    grad_scale = weighted_green * Complex{T}(-inv_radius - equation.decay, k)
    return -grad_scale * (dot(r_vec, trial_normal) * inv_radius), -weighted_green
end

function _beat_cpu_bm_regular_pair_blocks(
    test_data::BeatCpuElementData{T}, trial_data::BeatCpuElementData{T},
    test_quad::BeatCpuRegularQuadratureData{T}, trial_quad::BeatCpuRegularQuadratureData{T},
    normal_product::T, jac_scale::T, k::T, equation::BeatCpuPressureEquation{T},
) where {T<:AbstractFloat}
    lhs_block = zero(MMatrix{3,3,Complex{T},9})
    rhs_block = zero(MVector{3,Complex{T}})
    @inbounds for test_q in eachindex(test_quad.weights), trial_q in eachindex(trial_quad.weights)
        lhs_scale, rhs_scale = _beat_cpu_pressure_terms(
            trial_quad.points[trial_q] - test_quad.points[test_q], trial_data.normal,
            test_quad.weights[test_q] * trial_quad.weights[trial_q] * jac_scale, k, equation,
        )
        test_basis = test_quad.basis[test_q]
        rhs_block .+= test_basis .* rhs_scale
        lhs_block .+= (test_basis * transpose(trial_quad.basis[trial_q])) .* lhs_scale
    end
    return lhs_block, rhs_block
end

function _beat_cpu_bm_pair_blocks(
    test_vertices::NTuple{3,SVector{3,T}}, trial_vertices::NTuple{3,SVector{3,T}},
    test_normal::SVector{3,T}, trial_normal::SVector{3,T},
    test_curls::NTuple{3,SVector{3,T}}, trial_curls::NTuple{3,SVector{3,T}},
    normal_product::T, jac_scale::T, k::T, equation::BeatCpuPressureEquation{T},
    test_points, trial_points, weights,
) where {T<:AbstractFloat}
    lhs_block = zero(MMatrix{3,3,Complex{T},9})
    rhs_block = zero(MVector{3,Complex{T}})
    @inbounds for q in eachindex(weights)
        lhs_scale, rhs_scale = _beat_cpu_pressure_terms(
            local_to_global(trial_vertices, trial_points[q]) - local_to_global(test_vertices, test_points[q]),
            trial_normal, weights[q] * jac_scale, k, equation,
        )
        test_basis = p1_values(test_points[q])
        rhs_block .+= test_basis .* rhs_scale
        lhs_block .+= (test_basis * transpose(p1_values(trial_points[q]))) .* lhs_scale
    end
    return lhs_block, rhs_block
end

# Vectorised touching pairs; compare the Burton-Miller method in BeatEngineCpuSimd.jl.
function _beat_cpu_bm_pair_blocks(
    test_vertices::NTuple{3,SVector{3,T}}, trial_vertices::NTuple{3,SVector{3,T}},
    test_normal::SVector{3,T}, trial_normal::SVector{3,T},
    test_curls::NTuple{3,SVector{3,T}}, trial_curls::NTuple{3,SVector{3,T}},
    normal_product::T, jac_scale::T, k::T, equation::BeatCpuPressureEquation{T},
    test_points::BeatCpuDuffyCoords{T}, trial_points::BeatCpuDuffyCoords{T}, w::Vector{T},
) where {T<:AbstractFloat}
    inv4pi = inv(T(4) * T(pi))
    decay = equation.decay
    a0 = test_vertices[1]
    ae1 = test_vertices[2] - a0
    ae2 = test_vertices[3] - a0
    b0 = trial_vertices[1]
    be1 = trial_vertices[2] - b0
    be2 = trial_vertices[3] - b0
    d0 = b0 - a0
    snx, sny, snz = trial_normal
    u1, u2 = test_points.xi, test_points.eta
    v1, v2 = trial_points.xi, trial_points.eta
    l11r = l21r = l31r = l12r = l22r = l32r = l13r = l23r = l33r = zero(T)
    l11i = l21i = l31i = l12i = l22i = l32i = l13i = l23i = l33i = zero(T)
    r1r = r2r = r3r = r1i = r2i = r3i = zero(T)
    @inbounds @simd for q in eachindex(w)
        a1 = u1[q]
        a2 = u2[q]
        b1 = v1[q]
        b2 = v2[q]
        t1 = one(T) - a1 - a2
        s1 = one(T) - b1 - b2
        rx = d0[1] + b1 * be1[1] + b2 * be2[1] - a1 * ae1[1] - a2 * ae2[1]
        ry = d0[2] + b1 * be1[2] + b2 * be2[2] - a1 * ae1[2] - a2 * ae2[2]
        rz = d0[3] + b1 * be1[3] + b2 * be2[3] - a1 * ae1[3] - a2 * ae2[3]
        r2 = muladd(rx, rx, muladd(ry, ry, rz * rz))
        inv_r = ifelse(r2 > zero(T), inv(sqrt(r2)), zero(T))
        r = r2 * inv_r
        sine, cosine = _beat_cpu_fast_sincos(k * r)
        scale = inv_r * inv4pi * (w[q] * jac_scale) * _beat_cpu_decay(equation, r)
        wgr = cosine * scale
        wgi = sine * scale
        td = muladd(rx, snx, muladd(ry, sny, rz * snz)) * inv_r
        lsr = (wgr * (inv_r + decay) + wgi * k) * td
        lsi = (wgi * (inv_r + decay) - wgr * k) * td
        r1r = muladd(t1, -wgr, r1r)
        r1i = muladd(t1, -wgi, r1i)
        r2r = muladd(a1, -wgr, r2r)
        r2i = muladd(a1, -wgi, r2i)
        r3r = muladd(a2, -wgr, r3r)
        r3i = muladd(a2, -wgi, r3i)
        p11 = t1 * s1
        l11r = muladd(p11, lsr, l11r)
        l11i = muladd(p11, lsi, l11i)
        p21 = a1 * s1
        l21r = muladd(p21, lsr, l21r)
        l21i = muladd(p21, lsi, l21i)
        p31 = a2 * s1
        l31r = muladd(p31, lsr, l31r)
        l31i = muladd(p31, lsi, l31i)
        p12 = t1 * b1
        l12r = muladd(p12, lsr, l12r)
        l12i = muladd(p12, lsi, l12i)
        p22 = a1 * b1
        l22r = muladd(p22, lsr, l22r)
        l22i = muladd(p22, lsi, l22i)
        p32 = a2 * b1
        l32r = muladd(p32, lsr, l32r)
        l32i = muladd(p32, lsi, l32i)
        p13 = t1 * b2
        l13r = muladd(p13, lsr, l13r)
        l13i = muladd(p13, lsi, l13i)
        p23 = a1 * b2
        l23r = muladd(p23, lsr, l23r)
        l23i = muladd(p23, lsi, l23i)
        p33 = a2 * b2
        l33r = muladd(p33, lsr, l33r)
        l33i = muladd(p33, lsi, l33i)
    end
    lhs_block = MMatrix{3,3,Complex{T},9}(Complex{T}(l11r, l11i), Complex{T}(l21r, l21i), Complex{T}(l31r, l31i), Complex{T}(l12r, l12i), Complex{T}(l22r, l22i), Complex{T}(l32r, l32i), Complex{T}(l13r, l13i), Complex{T}(l23r, l23i), Complex{T}(l33r, l33i))
    return lhs_block, MVector{3,Complex{T}}(Complex{T}(r1r, r1i), Complex{T}(r2r, r2i), Complex{T}(r3r, r3i))
end

# Vectorised regular pairs of one test element, in transposed storage.
# `first_trial` and `last_trial` bracket the trial sets, a mesh and its reflections,
# whose left-hand blocks are summed in the scratch before the one write.
function _beat_cpu_bm_regular_test_simd!(
    lhs, rhs, q_neumann, test_data::BeatCpuElementData{T}, test_quad::BeatCpuRegularQuadratureData{T},
    trial_elements, ssoa::BeatCpuRegularSoA{T},
    k::T, equation::BeatCpuPressureEquation{T,Damped}, scratch::BeatCpuRegularScratch{T}, skip_adjacent::Bool,
    excluded::Vector{Int32}=_NEAR_STATIC_NONE,
    blocks=1:_BEAT_CPU_REGULAR_BLOCK_SIZE:ssoa.n, first_trial::Bool=true, last_trial::Bool=true,
) where {T<:AbstractFloat,Damped}
    block = _BEAT_CPU_REGULAR_BLOCK_SIZE
    inv4pi = inv(T(4) * T(pi))
    area4 = T(4) * test_data.area
    decay = equation.decay
    # _beat_cpu_green_block! leaves k r in `phase`.
    decay_per_phase = decay / k
    (; jac, are, aim, rsr, rsi, lre, lim, rre, rim, inv_r, phase, td, wgr, wgi) = scratch
    dp0_dofs = ssoa.dp0_dofs
    @inbounds for j0 in blocks
        m = min(block, ssoa.n - j0 + 1)
        off = j0 - 1
        _beat_cpu_block_jacobians!(jac, ssoa, test_data.face, area4, off, m, skip_adjacent, excluded)
        driven = _beat_cpu_block_driven(q_neumann, dp0_dofs, off, m)
        first_trial && (fill!(lre, zero(T)); fill!(lim, zero(T)))
        fill!(rre, zero(T)); fill!(rim, zero(T))
        for tq in eachindex(test_quad.weights)
            fill!(are, zero(T)); fill!(aim, zero(T)); fill!(rsr, zero(T)); fill!(rsi, zero(T))
            for sq in eachindex(ssoa.weights)
                b1, b2, b3 = ssoa.basis[sq]
                w0 = test_quad.weights[tq] * ssoa.weights[sq]
                _beat_cpu_green_block!(scratch, ssoa, test_quad.points[tq], sq, w0, k, inv4pi, off, m)
                Damped && @simd ivdep for j in 1:m
                    damping = _beat_cpu_fast_exp(-decay_per_phase * phase[j])
                    wgr[j] *= damping
                    wgi[j] *= damping
                end
                driven && @simd ivdep for j in 1:m
                    rsr[j] -= wgr[j]
                    rsi[j] -= wgi[j]
                end
                @simd ivdep for j in 1:m
                    slope = inv_r[j] + decay
                    lsr = (wgr[j] * slope + wgi[j] * k) * td[j]
                    lsi = (wgi[j] * slope - wgr[j] * k) * td[j]
                    are[j, 1] = muladd(b1, lsr, are[j, 1])
                    are[j, 2] = muladd(b2, lsr, are[j, 2])
                    are[j, 3] = muladd(b3, lsr, are[j, 3])
                    aim[j, 1] = muladd(b1, lsi, aim[j, 1])
                    aim[j, 2] = muladd(b2, lsi, aim[j, 2])
                    aim[j, 3] = muladd(b3, lsi, aim[j, 3])
                end
            end
            tb = test_quad.basis[tq]
            for col in 1:3, row in 1:3
                t = tb[row]
                idx = row + 3 * (col - 1)
                @simd ivdep for j in 1:m
                    lre[j, idx] = muladd(t, are[j, col], lre[j, idx])
                    lim[j, idx] = muladd(t, aim[j, col], lim[j, idx])
                end
            end
            driven && for row in 1:3
                t = tb[row]
                @simd ivdep for j in 1:m
                    rre[j, row] = muladd(t, rsr[j], rre[j, row])
                    rim[j, row] = muladd(t, rsi[j], rim[j, row])
                end
            end
        end
        driven && _beat_cpu_add_block_sources!(
            rhs, q_neumann, rre, rim, lre, lim, jac, dp0_dofs, test_data.p1_dofs, off, m,
        )
        skip_adjacent && _beat_cpu_clear_touching!(lre, lim, ssoa.at_vertex, test_data.face, off, m)
        first_trial && _beat_cpu_clear_excluded!(lre, lim, excluded, off, m)
        last_trial && _beat_cpu_scatter_block!(lhs, ssoa.scatter[off ÷ block + 1], lre, lim, test_data.p1_dofs)
    end
    return nothing
end

# The static near correction: these equations keep -D and -S only, at k + i decay.
function _near_static_foreach_bm_block(f, plan, p1_space, dp0_space, k, equation::BeatCpuPressureEquation, ::Type{C}) where {C}
    wavenumber = iszero(equation.decay) ? k : complex(Float64(k), Float64(equation.decay))
    return _near_static_foreach_block(plan, p1_space, dp0_space, wavenumber) do rows, columns, dp0, block
        f(rows, columns, dp0, C.(-block.double_layer), C.(-block.single_layer))
    end
end
