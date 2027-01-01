# Near-field Taylor moments for the static near-correction scheme.
#
# Every Burton-Miller pair term is exp(ikr) times a k-independent factor, so
# the selected near and singular pairs (`near_correction_static_selection`)
# are integrated once per request, in Float64, as Taylor moments in k about
# k0 = 0, and each frequency rebuilds their blocks by contraction with no
# quadrature. The moment schema, term-count rule, pair tiers and the exact
# static inner-integral formula set are in docs/near-correction-static.md; the
# 21 values per term below are the first 21 of that 25-value schema.
#
# Per pair and term n (n = 0 .. terms-1), 21 doubles, each over 4 pi:
#   1:9    Md[i,j] = int int phi_i psi_j r^(n-3) (y-x).n_y     (row-major, i test)
#   10:12  Mk[i]   = int int phi_i       r^(n-3) (x-y).n_x
#   13:21  Mg[i,j] = int int phi_i psi_j r^(n-1)               (row-major)
# The schema's other four moments, the row sums of Mg and its total, follow
# because the P1 trial bases sum to one. The r^(n-3) moments of n = 1 carry
# the coefficient (n - 1) = 0 about k0 = 0 and are stored as zero.
#
# Contraction at signed wavenumber k: alpha_n = (ik)^n/n!, beta_n = (n-1) alpha_n,
#   S = rows(sum alpha Mg),  K' = sum beta Mk,  D = sum beta Md,
#   H = (curl_i . curl_j) total(sum alpha Mg) - k^2 (n_x . n_y) sum alpha Mg,
# which is BEAT's pair kernel (`_beat_cpu_accumulate_pair!`) term by term.
#
# Tier 1 pairs integrate every term with exact inner integrals over the flat
# trial triangle (Wilton/Graglia recursions for int R^q and int (rho-rho0) R^q,
# with the solid angle and the edge-log terms) and an adaptive outer rule on
# the test triangle, graded toward the contact down to a floor. Band pairs use
# fixed Gauss rules: conical tensor rules for separated pairs, Sauter-Schwab
# rules for touching ones.

export NearCorrectionStaticMoments,
    build_near_correction_static_moments,
    near_correction_static_blocks,
    near_correction_static_term_count,
    near_correction_static_pair_moments,
    near_correction_static_inner_integrals,
    NEAR_STATIC_MOMENT_STRIDE

const NEAR_STATIC_MOMENT_STRIDE = 21
# The first omitted Taylor term is below this, relative to the static term.
const NEAR_STATIC_TERM_TOLERANCE = 1.0e-9
const NEAR_STATIC_MAX_TERMS = 60
# One real band about k0 = 0 covers k * reach up to this: at most 51 terms,
# and series cancellation of exp(12) x 1e-16, about 2e-11 of the static term.
const NEAR_STATIC_REAL_BAND_LIMIT = 12.0
const _NEAR_STATIC_INV_4PI = 1 / (4 * pi)

"""Taylor terms for a pair with x = |k| * reach (the schema's real-band rule).

The smallest N > x whose omitted dG/dr tail, at most x^N/(N-1)!/(1-x/N), is
below `NEAR_STATIC_TERM_TOLERANCE` of the static term.
"""
function near_correction_static_term_count(x::Real)
    x >= 0 || error("near_correction_static_term_count: x must be non-negative.")
    n = 1
    power = 1.0  # x^(n-1)/(n-1)!
    while n < NEAR_STATIC_MAX_TERMS
        if n > x
            lead = x * power
            lead / (1 - x / n) <= NEAR_STATIC_TERM_TOLERANCE && return n
        end
        power *= x / n
        n += 1
    end
    return NEAR_STATIC_MAX_TERMS
end

# ---------------------------------------------------------------------------
# Exact inner integrals over a flat triangle.

struct _NearStaticPlane
    v1::SVector{3,Float64}
    normal::SVector{3,Float64}
    starts::NTuple{3,SVector{3,Float64}}
    tangents::NTuple{3,SVector{3,Float64}}
    lengths::NTuple{3,Float64}
    outward::NTuple{3,SVector{3,Float64}}
    gradients::NTuple{3,SVector{3,Float64}}
    coplanar_tolerance::Float64
end

function _near_static_plane(vertices::NTuple{3,SVector{3,Float64}}, normal::SVector{3,Float64})
    oriented = normalize(cross(vertices[2] - vertices[1], vertices[3] - vertices[1]))
    starts = (vertices[1], vertices[2], vertices[3])
    ends = (vertices[2], vertices[3], vertices[1])
    lengths = ntuple(e -> norm(ends[e] - starts[e]), 3)
    tangents = ntuple(e -> (ends[e] - starts[e]) / lengths[e], 3)
    outward = ntuple(e -> cross(tangents[e], oriented), 3)
    # Heights are measured along the face's own unit normal (on the side of the
    # given one): a normal carried in Float32 is tilted by about 1e-8, which
    # would put points of the face itself off its plane and turn the in-plane
    # solid angle 0 into +-2 pi.
    plane_normal = dot(oriented, normal) >= 0 ? oriented : -oriented
    return _NearStaticPlane(
        vertices[1], plane_normal, starts, tangents, lengths, outward,
        surface_gradients(vertices), 1.0e-12 * maximum(lengths),
    )
end

"""Scratch for one inner evaluation: line integrals K and surface integrals I, V."""
struct _NearStaticInnerWork
    K::Matrix{Float64}             # K[q + 2, e] = int_e R^q dl, q = -1 .. qtop + 2
    I::Vector{Float64}             # I[q + 2] = int R^q dS, q = -1 .. qtop
    V::Vector{SVector{3,Float64}}  # V[q + 4] = int (rho - rho0) R^q dS, q = -3 .. qtop (q = -2 unused)
    qtop::Int
end

function _NearStaticInnerWork(terms::Int)
    qtop = max(terms - 2, -1)
    return _NearStaticInnerWork(
        zeros(qtop + 4, 3), zeros(qtop + 3), fill(zero(SVector{3,Float64}), qtop + 4), qtop,
    )
end

"""Exact inner integrals of the trial plane at `x`.

Fills `work` and returns (d, signed solid angle d * int R^-3, projection rho0).
Recursions (Graglia 1993): for each edge, K_-1 = log((R+ + l+)/(R- + l-)),
K_0 = length, K_q = (q R0^2 K_(q-2) + l+ R+^q - l- R-^q)/(q+1); then
I_-1 = -|d| Omega + sum P0 K_-1, I_q = (q d^2 I_(q-2) + sum P0 K_q)/(q+2),
V_-3 = -sum m K_-1 and V_q = sum m K_(q+2)/(q+2).
"""
function _near_static_inner!(work::_NearStaticInnerWork, plane::_NearStaticPlane, x::SVector{3,Float64})
    d = dot(x - plane.v1, plane.normal)
    abs(d) <= plane.coplanar_tolerance && (d = 0.0)
    absolute_d = abs(d)
    rho0 = x - d * plane.normal
    qtop = work.qtop
    K = work.K
    omega = 0.0
    p0s = MVector{3,Float64}(undef)
    @inbounds for e in 1:3
        w = plane.starts[e] - rho0
        p0 = dot(w, plane.outward[e])
        p0s[e] = p0
        lm = dot(w, plane.tangents[e])
        lp = lm + plane.lengths[e]
        r0sq = p0 * p0 + d * d
        rm = sqrt(r0sq + lm * lm)
        rp = sqrt(r0sq + lp * lp)
        if abs(p0) > 0
            omega += atan(p0 * lp, r0sq + absolute_d * rp) - atan(p0 * lm, r0sq + absolute_d * rm)
        end
        floor_sq = floatmin(Float64)
        f = if lm >= 0
            log((rp + lp) / max(rm + lm, floor_sq))
        elseif lp <= 0
            log((rm - lm) / max(rp - lp, floor_sq))
        else
            log((rp + lp) * (rm - lm) / max(r0sq, floor_sq))
        end
        K[1, e] = f
        K[2, e] = plane.lengths[e]
        rpq = 1.0
        rmq = 1.0
        for q in 1:(qtop + 2)
            rpq *= rp
            rmq *= rm
            K[q + 2, e] = (q * r0sq * K[q, e] + lp * rpq - lm * rmq) / (q + 1)
        end
    end
    I = work.I
    V = work.V
    @inbounds begin
        I[1] = -absolute_d * omega + p0s[1] * K[1, 1] + p0s[2] * K[1, 2] + p0s[3] * K[1, 3]
        qtop >= 0 && (I[2] = 0.5 * (p0s[1] * K[2, 1] + p0s[2] * K[2, 2] + p0s[3] * K[2, 3]))
        for q in 1:qtop
            I[q + 2] = (q * d * d * I[q] + p0s[1] * K[q + 2, 1] + p0s[2] * K[q + 2, 2] + p0s[3] * K[q + 2, 3]) / (q + 2)
        end
        V[1] = -(plane.outward[1] * K[1, 1] + plane.outward[2] * K[1, 2] + plane.outward[3] * K[1, 3])
        for q in -1:qtop
            V[q + 4] = (plane.outward[1] * K[q + 4, 1] + plane.outward[2] * K[q + 4, 2] + plane.outward[3] * K[q + 4, 3]) / (q + 2)
        end
    end
    signed_omega = d > 0 ? omega : d < 0 ? -omega : 0.0
    return d, signed_omega, rho0
end

"""Inner integrals over a flat triangle at `x`, for tests and the reference.

Returns (I, V, d, signed_omega) with I[q] = int R^q dS for q = -1 .. qtop and
V[q] = int (rho - rho0) R^q dS for q = -3 and -1 .. qtop, as Dicts.
"""
function near_correction_static_inner_integrals(vertices, normal, x, qtop::Int)
    plane = _near_static_plane(
        (SVector{3,Float64}(vertices[1]), SVector{3,Float64}(vertices[2]), SVector{3,Float64}(vertices[3])),
        SVector{3,Float64}(normal),
    )
    work = _NearStaticInnerWork(qtop + 2)
    d, signed_omega, _ = _near_static_inner!(work, plane, SVector{3,Float64}(x))
    I = Dict(q => work.I[q + 2] for q in -1:qtop)
    V = Dict(q => work.V[q + 4] for q in vcat(-3, collect(-1:qtop)))
    return (I=I, V=V, d=d, signed_omega=signed_omega)
end

# Add one outer point's contribution (weight includes Jacobians and 1/(4 pi)).
@inline function _near_static_add_exact_point!(
    out::Vector{Float64}, work::_NearStaticInnerWork, plane::_NearStaticPlane,
    x::SVector{3,Float64}, phi::SVector{3,Float64}, weight::Float64,
    test_normal::SVector{3,Float64}, first_term::Int, last_term::Int,
)
    d, signed_omega, rho0 = _near_static_inner!(work, plane, x)
    offset = rho0 - plane.v1
    g1, g2, g3 = plane.gradients
    psi0 = SVector{3,Float64}(1.0 + dot(g1, offset), dot(g2, offset), dot(g3, offset))
    normal_product = dot(test_normal, plane.normal)
    I = work.I
    V = work.V
    @inbounds for n in first_term:last_term
        base = NEAR_STATIC_MOMENT_STRIDE * n
        # r^(n-1): q = n - 1.
        Iq = I[n + 1]
        Vq = V[n + 3]
        inner_g = SVector{3,Float64}(psi0[1] * Iq + dot(g1, Vq), psi0[2] * Iq + dot(g2, Vq), psi0[3] * Iq + dot(g3, Vq))
        inner_d = zero(SVector{3,Float64})
        inner_k = 0.0
        if n == 0
            V3 = V[1]
            inner_d = -SVector{3,Float64}(
                psi0[1] * signed_omega + d * dot(g1, V3),
                psi0[2] * signed_omega + d * dot(g2, V3),
                psi0[3] * signed_omega + d * dot(g3, V3),
            )
            inner_k = normal_product * signed_omega - dot(test_normal, V3)
        elseif n >= 2
            Ip = I[n - 1]
            Vp = V[n + 1]
            inner_d = -d * SVector{3,Float64}(psi0[1] * Ip + dot(g1, Vp), psi0[2] * Ip + dot(g2, Vp), psi0[3] * Ip + dot(g3, Vp))
            inner_k = d * normal_product * Ip - dot(test_normal, Vp)
        end
        if n != 1
            for i in 1:3
                wi = weight * phi[i]
                out[base + 3 * (i - 1) + 1] += wi * inner_d[1]
                out[base + 3 * (i - 1) + 2] += wi * inner_d[2]
                out[base + 3 * (i - 1) + 3] += wi * inner_d[3]
                out[base + 9 + i] += wi * inner_k
            end
        end
        for i in 1:3
            wi = weight * phi[i]
            out[base + 12 + 3 * (i - 1) + 1] += wi * inner_g[1]
            out[base + 12 + 3 * (i - 1) + 2] += wi * inner_g[2]
            out[base + 12 + 3 * (i - 1) + 3] += wi * inner_g[3]
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Adaptive outer rule for tier 1: tensor Gauss-Kronrod 7/15 panels on fans of
# the test triangle, split by direction where the embedded Gauss rule
# disagrees, never below the contact floor.

const _NEAR_STATIC_KRONROD = let
    # QUADPACK qk15 on [-1, 1]: Kronrod nodes (positive half), weights, and the
    # 7-point Gauss weights on the even-indexed nodes.
    xgk = (0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
           0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
           0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
           0.207784955007898467600689403773245, 0.0)
    wgk = (0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
           0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
           0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
           0.204432940075298892414161999234649, 0.209482141084727828012999174891714)
    wg = (0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
          0.381830050505118944950369775488975, 0.417959183673469387755102040816327)
    nodes = Float64[]
    kronrod = Float64[]
    gauss = Float64[]
    for i in 1:7
        push!(nodes, -xgk[i]); push!(kronrod, wgk[i]); push!(gauss, iseven(i) ? wg[i ÷ 2] : 0.0)
    end
    push!(nodes, 0.0); push!(kronrod, wgk[8]); push!(gauss, wg[4])
    for i in 7:-1:1
        push!(nodes, xgk[i]); push!(kronrod, wgk[i]); push!(gauss, iseven(i) ? wg[i ÷ 2] : 0.0)
    end
    # Map to [0, 1].
    (nodes=(nodes .+ 1) ./ 2, kronrod=kronrod ./ 2, gauss=gauss ./ 2)
end

# A fan maps the unit square onto the triangle (anchor, B, C): u runs from B
# to C and v from the anchor (v = 0) to the edge BC (v = 1). When the edge BC
# is a contact (`edge_contact`), v = 1 - (1 - s)^2 grades the rule toward it:
# the Jacobian 2 (1 - s) turns the log singularity of the edge-log terms into
# a (1 - s) log(1 - s) one, which the panels' Gauss rules resolve far better.
struct _NearStaticFan
    anchor::SVector{2,Float64}
    edge_b::SVector{2,Float64}
    edge_c::SVector{2,Float64}
    jacobian::Float64  # |det(B - A, C - A)|
    edge_contact::Bool
end

function _NearStaticFan(a::SVector{2,Float64}, b::SVector{2,Float64}, c::SVector{2,Float64}, edge_contact::Bool=false)
    e1 = b - a
    e2 = c - a
    return _NearStaticFan(a, b, c, abs(e1[1] * e2[2] - e1[2] * e2[1]), edge_contact)
end

# The fan coordinate v and the Jacobian factor dv/ds * v at parameter s.
@inline function _near_static_fan_radial(fan::_NearStaticFan, s::Float64)
    fan.edge_contact || return s, s
    t = 1 - s
    v = 1 - t * t
    return v, 2 * t * v
end

@inline _near_static_fan_point(fan::_NearStaticFan, u::Float64, s::Float64) = begin
    v = _near_static_fan_radial(fan, s)[1]
    fan.anchor + v * ((1 - u) * (fan.edge_b - fan.anchor) + u * (fan.edge_c - fan.anchor))
end

struct _NearStaticPanel
    fan::Int
    u0::Float64
    u1::Float64
    v0::Float64
    v1::Float64
end

const _NEAR_REF_VERTICES = (SVector{2,Float64}(0, 0), SVector{2,Float64}(1, 0), SVector{2,Float64}(0, 1))

"""Fans of the test reference triangle, anchored where the integrand is singular."""
function _near_static_fans(
    kind::Int, orientation::NTuple{5,Int},
    test::NTuple{3,SVector{3,Float64}}, trial::NTuple{3,SVector{3,Float64}},
)
    R = _NEAR_REF_VERTICES
    if kind == NEAR_STATIC_KIND_COINCIDENT
        g = SVector{2,Float64}(1 / 3, 1 / 3)
        return [_NearStaticFan(g, R[1], R[2], true), _NearStaticFan(g, R[2], R[3], true), _NearStaticFan(g, R[3], R[1], true)]
    elseif kind == NEAR_STATIC_KIND_EDGE
        a, b = orientation[2], orientation[3]
        c = 6 - a - b
        return [_NearStaticFan(R[c], R[a], R[b], true)]
    elseif kind == NEAR_STATIC_KIND_VERTEX
        a = orientation[2]
        b = mod1(a + 1, 3)
        c = mod1(a + 2, 3)
        return [_NearStaticFan(R[a], R[b], R[c])]
    end
    # Separated (or geometrically touching, unwelded) pair: fan about the
    # point of the test face closest to the trial face.
    p = near_correction_triangle_distance(test, trial).test_point
    e1 = test[2] - test[1]
    e2 = test[3] - test[1]
    gram = SMatrix{2,2,Float64}(dot(e1, e1), dot(e2, e1), dot(e1, e2), dot(e2, e2))
    xi = gram \ SVector{2,Float64}(dot(p - test[1], e1), dot(p - test[1], e2))
    barycentric = SVector{3,Float64}(1 - xi[1] - xi[2], xi[1], xi[2])
    tolerance = 1.0e-9
    zero_count = count(b -> b <= tolerance, barycentric)
    if zero_count >= 2
        a = argmax(barycentric)
        return [_NearStaticFan(R[a], R[mod1(a + 1, 3)], R[mod1(a + 2, 3)])]
    end
    anchor = SVector{2,Float64}(clamp(xi[1], 0.0, 1.0), clamp(xi[2], 0.0, 1.0))
    if zero_count == 1
        # On the edge opposite the zero barycentric coordinate.
        z = argmin(barycentric)
        b = mod1(z + 1, 3)
        c = mod1(z + 2, 3)
        return [_NearStaticFan(anchor, R[c], R[z]), _NearStaticFan(anchor, R[z], R[b])]
    end
    return [_NearStaticFan(anchor, R[1], R[2]), _NearStaticFan(anchor, R[2], R[3]), _NearStaticFan(anchor, R[3], R[1])]
end

# Raw static-term norms of a difference vector (first 21 entries): the r^-3
# moments (Md, Mk) and the r^-1 moments (Mg), kept apart because their units
# differ; `_near_static_error` scales them.
struct _NearStaticNorms
    d::Float64
    g::Float64
end

@inline function _NearStaticNorms(a::AbstractVector{Float64}, b::AbstractVector{Float64})
    ed = 0.0
    eg = 0.0
    @inbounds for c in 1:12
        ed += (a[c] - b[c])^2
    end
    @inbounds for c in 13:21
        eg += (a[c] - b[c])^2
    end
    return _NearStaticNorms(sqrt(ed), sqrt(eg))
end

@inline _near_static_error(n::_NearStaticNorms, scale_g::Float64, scale_d::Float64) = max(n.g / scale_g, n.d / scale_d)

struct _NearStaticPanelResult
    values::Vector{Float64}
    error_u::_NearStaticNorms
    error_v::_NearStaticNorms
    error::_NearStaticNorms
    extent_u::Float64
    extent_v::Float64
end

function _near_static_panel!(
    work::_NearStaticInnerWork, point_values::Vector{Float64}, panel::_NearStaticPanel,
    fans::Vector{_NearStaticFan}, test::NTuple{3,SVector{3,Float64}}, test_area::Float64,
    test_normal::SVector{3,Float64}, plane::_NearStaticPlane,
)
    # The static term only: it carries the singularities the panels resolve.
    fan = fans[panel.fan]
    rule = _NEAR_STATIC_KRONROD
    du = panel.u1 - panel.u0
    dv = panel.v1 - panel.v0
    stride = NEAR_STATIC_MOMENT_STRIDE
    values = zeros(stride)
    gauss_u = zeros(stride)   # Gauss in u, Kronrod in v
    gauss_v = zeros(stride)   # Kronrod in u, Gauss in v
    gauss_uv = zeros(stride)
    scale = 2 * test_area * fan.jacobian * du * dv
    @inbounds for iv in 1:15
        radial = panel.v0 + dv * rule.nodes[iv]
        jacobian_v = _near_static_fan_radial(fan, radial)[2]
        for iu in 1:15
            u = panel.u0 + du * rule.nodes[iu]
            reference = _near_static_fan_point(fan, u, radial)
            x = local_to_global(test, reference)
            phi = p1_values(reference)
            fill!(point_values, 0.0)
            _near_static_add_exact_point!(point_values, work, plane, x, phi, _NEAR_STATIC_INV_4PI * jacobian_v * scale, test_normal, 0, 0)
            wk = rule.kronrod[iu] * rule.kronrod[iv]
            wgu = rule.gauss[iu] * rule.kronrod[iv]
            wgv = rule.kronrod[iu] * rule.gauss[iv]
            wgg = rule.gauss[iu] * rule.gauss[iv]
            for c in 1:stride
                values[c] += wk * point_values[c]
                gauss_u[c] += wgu * point_values[c]
                gauss_v[c] += wgv * point_values[c]
                gauss_uv[c] += wgg * point_values[c]
            end
        end
    end
    error_u = _NearStaticNorms(values, gauss_u)
    error_v = _NearStaticNorms(values, gauss_v)
    error = _NearStaticNorms(values, gauss_uv)
    corner(u, v) = local_to_global(test, _near_static_fan_point(fan, u, v))
    x00 = corner(panel.u0, panel.v0)
    x10 = corner(panel.u1, panel.v0)
    x01 = corner(panel.u0, panel.v1)
    x11 = corner(panel.u1, panel.v1)
    extent_u = max(norm(x10 - x00), norm(x11 - x01))
    extent_v = max(norm(x01 - x00), norm(x11 - x10))
    return _NearStaticPanelResult(values, error_u, error_v, error, extent_u, extent_v)
end

"""Terms n >= 1 of a tier 1 pair on the panels the static term was graded on.

Their inner integrals are exact as well, and their outer integrands are
smoother than the static one's (r^(n-1) for n >= 1 and d r^(n-3) for n >= 2
vanish or stay bounded at contact), so the final panels' Kronrod 15 rule
resolves them. Their weights reach about exp(k reach) near the band limit,
which the embedded Gauss 7 rule alone does not resolve on an edge contact.
"""
function _near_static_higher_terms!(
    moments::Vector{Float64}, panels::Vector{_NearStaticPanel}, fans::Vector{_NearStaticFan},
    test::NTuple{3,SVector{3,Float64}}, test_area::Float64, test_normal::SVector{3,Float64},
    plane::_NearStaticPlane, terms::Int,
)
    rule = _NEAR_STATIC_KRONROD
    work = _NearStaticInnerWork(terms)
    nodes = 1:15
    @inbounds for panel in panels
        fan = fans[panel.fan]
        du = panel.u1 - panel.u0
        dv = panel.v1 - panel.v0
        scale = 2 * test_area * fan.jacobian * du * dv * _NEAR_STATIC_INV_4PI
        for iv in nodes
            radial = panel.v0 + dv * rule.nodes[iv]
            jacobian_v = _near_static_fan_radial(fan, radial)[2]
            for iu in nodes
                u = panel.u0 + du * rule.nodes[iu]
                reference = _near_static_fan_point(fan, u, radial)
                weight = rule.kronrod[iu] * rule.kronrod[iv] * jacobian_v * scale
                _near_static_add_exact_point!(
                    moments, work, plane, local_to_global(test, reference), p1_values(reference),
                    weight, test_normal, 1, terms - 1,
                )
            end
        end
    end
    return moments
end

"""Tier 1 moments of one pair: exact inner integrals, adaptive outer rule.

Returns (moments, panels, floor_limited, converged). `tolerance` bounds the
summed static-term error estimate relative to the static Mg (and, for the
r^-3 moments, the larger of their own size and Mg over the face diameter);
panels are never split below `contact_floor` times the smaller face height.
"""
function _near_static_tier1_moments(
    test::NTuple{3,SVector{3,Float64}}, trial::NTuple{3,SVector{3,Float64}},
    test_normal::SVector{3,Float64}, trial_normal::SVector{3,Float64},
    kind::Int, orientation::NTuple{5,Int}, terms::Int;
    tolerance::Float64=3.0e-7, contact_floor::Float64=1.0e-6, max_panels::Int=4000,
)
    stride = NEAR_STATIC_MOMENT_STRIDE
    plane = _near_static_plane(trial, trial_normal)
    work = _NearStaticInnerWork(1)
    point_values = zeros(stride)
    fans = _near_static_fans(kind, orientation, test, trial)
    test_area = norm(cross(test[2] - test[1], test[3] - test[1])) / 2
    trial_area = norm(cross(trial[2] - trial[1], trial[3] - trial[1])) / 2
    height = min(2 * test_area / _near_static_diameter(test), 2 * trial_area / _near_static_diameter(trial))
    floor_length = contact_floor * height
    diameter = max(_near_static_diameter(test), _near_static_diameter(trial))

    panels = [_NearStaticPanel(f, 0.0, 1.0, 0.0, 1.0) for f in eachindex(fans)]
    results = [_near_static_panel!(work, point_values, p, fans, test, test_area, test_normal, plane) for p in panels]
    total = zeros(stride)
    for r in results
        total .+= r.values
    end
    floor_limited = 0
    converged = false
    splittable = trues(length(panels))
    while true
        # Scales from the current totals: the static Mg, and for the r^-3
        # moments the larger of their own size and Mg over the diameter.
        sg = 0.0
        sd = 0.0
        @inbounds for c in 13:21
            sg += total[c]^2
        end
        @inbounds for c in 1:12
            sd += total[c]^2
        end
        sg = max(sqrt(sg), floatmin(Float64))
        sd = max(sqrt(sd), sg / diameter)
        # Panels at the contact floor are accepted as they are: their error
        # is the floor's, not the rule's, and splitting the rest cannot
        # reduce it.
        errors = [_near_static_error(r.error, sg, sd) for r in results]
        open_error = 0.0
        open_count = 0
        for (index, e) in enumerate(errors)
            splittable[index] || continue
            open_error += e
            open_count += 1
        end
        if open_error <= tolerance
            converged = true
            break
        end
        length(panels) >= max_panels && break
        target = tolerance / open_count
        new_panels = _NearStaticPanel[]
        new_results = _NearStaticPanelResult[]
        new_splittable = Bool[]
        split_any = false
        for (index, panel) in enumerate(panels)
            r = results[index]
            if !splittable[index] || errors[index] <= target
                push!(new_panels, panel); push!(new_results, r); push!(new_splittable, splittable[index])
                continue
            end
            error_u = _near_static_error(r.error_u, sg, sd)
            error_v = _near_static_error(r.error_v, sg, sd)
            can_u = r.extent_u > floor_length
            can_v = r.extent_v > floor_length
            # Split where the error is; a direction already at the floor is
            # not traded for the other, whose error is not the one to reduce.
            split_u = can_u && error_u >= 0.25 * error_v
            split_v = can_v && error_v >= 0.25 * error_u
            if !split_u && !split_v
                floor_limited += 1
                push!(new_panels, panel); push!(new_results, r); push!(new_splittable, false)
                continue
            end
            split_any = true
            total .-= r.values
            um = (panel.u0 + panel.u1) / 2
            vm = (panel.v0 + panel.v1) / 2
            us = split_u ? ((panel.u0, um), (um, panel.u1)) : ((panel.u0, panel.u1),)
            vs = split_v ? ((panel.v0, vm), (vm, panel.v1)) : ((panel.v0, panel.v1),)
            for (u0, u1) in us, (v0, v1) in vs
                child = _NearStaticPanel(panel.fan, u0, u1, v0, v1)
                cr = _near_static_panel!(work, point_values, child, fans, test, test_area, test_normal, plane)
                total .+= cr.values
                push!(new_panels, child); push!(new_results, cr); push!(new_splittable, true)
            end
        end
        panels = new_panels
        results = new_results
        splittable = new_splittable
        split_any || break
    end
    moments = zeros(stride * terms)
    for r in results
        for c in 1:stride
            moments[c] += r.values[c]
        end
    end
    terms > 1 && _near_static_higher_terms!(moments, panels, fans, test, test_area, test_normal, plane, terms)
    return (moments=moments, panels=length(panels), floor_limited=floor_limited, converged=converged)
end

# ---------------------------------------------------------------------------
# Band moments: fixed Gauss rules, every term from the same point pairs.

# Scatter one test point's (or one chunk's) inner sums into the moments:
# ag[j, n] (r^(n-1) psi_j), ad[j, n] (r^(n-3) (y-x).n_y psi_j), ak[n].
@inline function _near_static_scatter_outer!(moments, ag, ad, ak, phi, weight, terms)
    stride = NEAR_STATIC_MOMENT_STRIDE
    @inbounds for n in 1:terms
        base = stride * (n - 1)
        for i in 1:3
            wi = weight * phi[i]
            if n != 2
                moments[base + 3 * (i - 1) + 1] += wi * ad[1, n]
                moments[base + 3 * (i - 1) + 2] += wi * ad[2, n]
                moments[base + 3 * (i - 1) + 3] += wi * ad[3, n]
                moments[base + 9 + i] += wi * ak[n]
            end
            moments[base + 12 + 3 * (i - 1) + 1] += wi * ag[1, n]
            moments[base + 12 + 3 * (i - 1) + 2] += wi * ag[2, n]
            moments[base + 12 + 3 * (i - 1) + 3] += wi * ag[3, n]
        end
    end
    return moments
end

"""Band moments of a separated pair with a conical tensor rule on each face.

For each test point the trial sums run as SIMD loops over the trial points,
one term at a time, each term's weights the previous ones times r.
"""
function _near_static_tensor_moments(
    test::NTuple{3,SVector{3,Float64}}, trial::NTuple{3,SVector{3,Float64}},
    test_normal::SVector{3,Float64}, trial_normal::SVector{3,Float64},
    rule::TriangleRule{Float64}, terms::Int,
)
    test_scale = norm(cross(test[2] - test[1], test[3] - test[1]))
    trial_scale = norm(cross(trial[2] - trial[1], trial[3] - trial[1]))
    count = length(rule.weights)
    yx = zeros(count); yy = zeros(count); yz = zeros(count)
    psi1 = zeros(count); psi2 = zeros(count); psi3 = zeros(count)
    wy = zeros(count)
    @inbounds for q in 1:count
        y = local_to_global(trial, rule.points[q])
        psi = p1_values(rule.points[q])
        yx[q] = y[1]; yy[q] = y[2]; yz[q] = y[3]
        psi1[q] = psi[1]; psi2[q] = psi[2]; psi3[q] = psi[3]
        wy[q] = rule.weights[q] * trial_scale
    end
    rq = zeros(count); tg = zeros(count); td = zeros(count); tk = zeros(count)
    ag = zeros(3, terms); ad = zeros(3, terms); ak = zeros(terms)
    moments = zeros(NEAR_STATIC_MOMENT_STRIDE * terms)
    nyx, nyy, nyz = trial_normal
    nxx, nxy, nxz = test_normal
    @inbounds for p in 1:count
        x = local_to_global(test, rule.points[p])
        phi = p1_values(rule.points[p])
        x1, x2, x3 = x
        @simd for q in 1:count
            dx = yx[q] - x1
            dy = yy[q] - x2
            dz = yz[q] - x3
            r2 = dx * dx + dy * dy + dz * dz
            r = sqrt(r2)
            t = wy[q] / r
            s = t / r2
            rq[q] = r
            tg[q] = t
            td[q] = s * (dx * nyx + dy * nyy + dz * nyz)
            tk[q] = -s * (dx * nxx + dy * nxy + dz * nxz)
        end
        for n in 1:terms
            g1 = 0.0; g2 = 0.0; g3 = 0.0; d1 = 0.0; d2 = 0.0; d3 = 0.0; k1 = 0.0
            @simd for q in 1:count
                t = tg[q]; s = td[q]; r = rq[q]
                g1 += t * psi1[q]; g2 += t * psi2[q]; g3 += t * psi3[q]
                d1 += s * psi1[q]; d2 += s * psi2[q]; d3 += s * psi3[q]
                k1 += tk[q]
                tg[q] = t * r; td[q] = s * r; tk[q] *= r
            end
            ag[1, n] = g1; ag[2, n] = g2; ag[3, n] = g3
            ad[1, n] = d1; ad[2, n] = d2; ad[3, n] = d3
            ak[n] = k1
        end
        _near_static_scatter_outer!(moments, ag, ad, ak, phi, rule.weights[p] * test_scale * _NEAR_STATIC_INV_4PI, terms)
    end
    return moments
end

"""Band moments of a touching pair with a Sauter-Schwab (Duffy) rule.

The rule's point pairs run in chunks that stay in cache: per chunk the bases
and the three kernel weights are tabulated, then each term is one SIMD pass
over the chunk accumulating all 21 moments.
"""
function _near_static_duffy_moments(
    test::NTuple{3,SVector{3,Float64}}, trial::NTuple{3,SVector{3,Float64}},
    test_normal::SVector{3,Float64}, trial_normal::SVector{3,Float64},
    rule::DuffyRule{Float64}, terms::Int,
)
    stride = NEAR_STATIC_MOMENT_STRIDE
    jacobian = norm(cross(test[2] - test[1], test[3] - test[1])) *
        norm(cross(trial[2] - trial[1], trial[3] - trial[1])) * _NEAR_STATIC_INV_4PI
    moments = zeros(stride * terms)
    chunk = 512
    rq = zeros(chunk); tg = zeros(chunk); td = zeros(chunk); tk = zeros(chunk)
    f1 = zeros(chunk); f2 = zeros(chunk); f3 = zeros(chunk)
    p1 = zeros(chunk); p2 = zeros(chunk); p3 = zeros(chunk)
    total = length(rule.weights)
    @inbounds for start in 1:chunk:total
        m = min(chunk, total - start + 1)
        for c in 1:m
            q = start + c - 1
            x = local_to_global(test, rule.test_points[q])
            y = local_to_global(trial, rule.trial_points[q])
            delta = y - x
            r2 = dot(delta, delta)
            phi = p1_values(rule.test_points[q])
            psi = p1_values(rule.trial_points[q])
            f1[c] = phi[1]; f2[c] = phi[2]; f3[c] = phi[3]
            p1[c] = psi[1]; p2[c] = psi[2]; p3[c] = psi[3]
            if r2 > 0
                r = sqrt(r2)
                t = rule.weights[q] * jacobian / r
                s = t / r2
                rq[c] = r; tg[c] = t
                td[c] = s * dot(delta, trial_normal)
                tk[c] = -s * dot(delta, test_normal)
            else
                rq[c] = 0.0; tg[c] = 0.0; td[c] = 0.0; tk[c] = 0.0
            end
        end
        for n in 0:(terms - 1)
            g11 = 0.0; g12 = 0.0; g13 = 0.0; g21 = 0.0; g22 = 0.0; g23 = 0.0; g31 = 0.0; g32 = 0.0; g33 = 0.0
            d11 = 0.0; d12 = 0.0; d13 = 0.0; d21 = 0.0; d22 = 0.0; d23 = 0.0; d31 = 0.0; d32 = 0.0; d33 = 0.0
            k1 = 0.0; k2 = 0.0; k3 = 0.0
            @simd for c in 1:m
                t = tg[c]; s = td[c]; k = tk[c]; r = rq[c]
                a1 = t * f1[c]; a2 = t * f2[c]; a3 = t * f3[c]
                b1 = s * f1[c]; b2 = s * f2[c]; b3 = s * f3[c]
                q1 = p1[c]; q2 = p2[c]; q3 = p3[c]
                g11 += a1 * q1; g12 += a1 * q2; g13 += a1 * q3
                g21 += a2 * q1; g22 += a2 * q2; g23 += a2 * q3
                g31 += a3 * q1; g32 += a3 * q2; g33 += a3 * q3
                d11 += b1 * q1; d12 += b1 * q2; d13 += b1 * q3
                d21 += b2 * q1; d22 += b2 * q2; d23 += b2 * q3
                d31 += b3 * q1; d32 += b3 * q2; d33 += b3 * q3
                k1 += k * f1[c]; k2 += k * f2[c]; k3 += k * f3[c]
                tg[c] = t * r; td[c] = s * r; tk[c] = k * r
            end
            base = stride * n
            if n != 1
                moments[base + 1] += d11; moments[base + 2] += d12; moments[base + 3] += d13
                moments[base + 4] += d21; moments[base + 5] += d22; moments[base + 6] += d23
                moments[base + 7] += d31; moments[base + 8] += d32; moments[base + 9] += d33
                moments[base + 10] += k1; moments[base + 11] += k2; moments[base + 12] += k3
            end
            moments[base + 13] += g11; moments[base + 14] += g12; moments[base + 15] += g13
            moments[base + 16] += g21; moments[base + 17] += g22; moments[base + 18] += g23
            moments[base + 19] += g31; moments[base + 20] += g32; moments[base + 21] += g33
        end
    end
    return moments
end

"""Moments of one pair from its geometry (Float64), for the cache, tests and the reference.

`trial` and `trial_normal` are the trial face as integrated (reflected for an
image pair). Tier 1 pairs use the exact statics and the adaptive outer rule
(keywords as `_near_static_tier1_moments`); band pairs the Gauss rule of
`rule_order` (`duffy_rules` maps orientation keys to remapped Duffy rules).
Returns the moment vector (21 per term).
"""
function near_correction_static_pair_moments(
    test, trial, test_normal, trial_normal, kind::Int, orientation::NTuple{5,Int},
    tier::Int, rule_order::Int, terms::Int;
    tensor_rules=nothing, duffy_rules=nothing,
    tolerance::Float64=3.0e-7, contact_floor::Float64=1.0e-6, max_panels::Int=4000,
)
    terms >= 1 || error("near_correction_static_pair_moments: terms must be at least 1.")
    test64 = (SVector{3,Float64}(test[1]), SVector{3,Float64}(test[2]), SVector{3,Float64}(test[3]))
    trial64 = (SVector{3,Float64}(trial[1]), SVector{3,Float64}(trial[2]), SVector{3,Float64}(trial[3]))
    nx = SVector{3,Float64}(test_normal)
    ny = SVector{3,Float64}(trial_normal)
    if tier == NEAR_STATIC_TIER_EXACT
        result = _near_static_tier1_moments(test64, trial64, nx, ny, kind, orientation, terms;
            tolerance=tolerance, contact_floor=contact_floor, max_panels=max_panels)
        return result.moments
    elseif kind == NEAR_STATIC_KIND_REGULAR
        rule = tensor_rules === nothing ? tensor_triangle_rule(Float64, rule_order) : tensor_rules[rule_order]
        return _near_static_tensor_moments(test64, trial64, nx, ny, rule, terms)
    end
    rule = if duffy_rules === nothing
        base = Dict(kind_symbol => duffy_rule(Float64, rule_order, kind_symbol)
                    for kind_symbol in (:coincident, :edge_adjacent, :vertex_adjacent))
        rules = DuffyRule{Float64}[]
        index = rule_for_singular_orientation!(rules, Dict{NTuple{5,Int},Int}(), base,
            near_correction_static_adjacency(NearCorrectionStaticPair(0, 0, 1, kind, tier, rule_order, 0.0, orientation)))
        rules[index]
    else
        duffy_rules[(rule_order, orientation)]
    end
    return _near_static_duffy_moments(test64, trial64, nx, ny, rule, terms)
end

# ---------------------------------------------------------------------------
# The cache.

"""Moments of every pair of a static selection, built once per request.

`data[offsets[p] + 21 n + c]` is component c of term n of pair p. `k_max` is
the largest |k| the term counts cover. Diagnostics: `build_seconds` (wall),
`tier1_seconds` and `band_seconds` (summed over threads), panel counts and
floor-limited panels of tier 1.
"""
struct NearCorrectionStaticMoments
    selection::NearCorrectionStaticSelection
    terms::Vector{Int}
    offsets::Vector{Int}
    data::Vector{Float64}
    reach::Vector{Float64}
    curl_products::Vector{SMatrix{3,3,Float64,9}}
    normal_products::Vector{Float64}
    k_max::Float64
    build_seconds::Float64
    tier1_seconds::Float64
    band_seconds::Float64
    tier1_panels::Int
    tier1_floor_limited::Int
    tier1_unconverged::Int
end

function _near_static_pair_faces(mesh::BoundaryMesh, selection::NearCorrectionStaticSelection, pair::NearCorrectionStaticPair)
    transform = selection.transforms[pair.transform]
    test = mesh.face_vertices[pair.test_index]
    test64 = (SVector{3,Float64}(test[1]), SVector{3,Float64}(test[2]), SVector{3,Float64}(test[3]))
    trial = reflect_vertices(transform, mesh.face_vertices[pair.trial_index])
    trial64 = (SVector{3,Float64}(trial[1]), SVector{3,Float64}(trial[2]), SVector{3,Float64}(trial[3]))
    test_normal = SVector{3,Float64}(mesh.normals[pair.test_index])
    trial_normal = SVector{3,Float64}(reflect_normal(transform, mesh.normals[pair.trial_index]))
    return test64, trial64, test_normal, trial_normal, transform
end

"""Build the moment cache for `selection` on `mesh`, covering |k| <= `k_max`.

Refuses when k_max times the largest pair reach exceeds the real band's limit
(`NEAR_STATIC_REAL_BAND_LIMIT`). Pairs run largest-first on all threads.
"""
function build_near_correction_static_moments(
    mesh::BoundaryMesh{T}, selection::NearCorrectionStaticSelection;
    k_max::Real, threaded::Bool=true,
    tolerance::Float64=3.0e-7, contact_floor::Float64=1.0e-6, max_panels::Int=4000,
) where {T<:AbstractFloat}
    isfinite(k_max) && k_max >= 0 || error("build_near_correction_static_moments: k_max must be finite and non-negative.")
    start = time()
    pairs = selection.pairs
    count = length(pairs)
    reach = zeros(count)
    curl_products = Vector{SMatrix{3,3,Float64,9}}(undef, count)
    normal_products = zeros(count)
    for (index, pair) in enumerate(pairs)
        for face in (pair.test_index, pair.trial_index)
            mesh.areas[face] > 0 && all(isfinite, mesh.normals[face]) || error(
                "Face $(face) of the mesh has no area, so the near-field moments of its pairs cannot be integrated. " *
                "Remove degenerate triangles from the mesh, or turn the static near correction off.",
            )
        end
        test, trial, nx, ny, transform = _near_static_pair_faces(mesh, selection, pair)
        reach[index] = maximum(norm(a - b) for a in test, b in trial)
        test_curls = surface_curls(mesh.face_vertices[pair.test_index], mesh.normals[pair.test_index])
        trial_curls = map(c -> reflect_curl(transform, c),
            surface_curls(mesh.face_vertices[pair.trial_index], mesh.normals[pair.trial_index]))
        curl_products[index] = SMatrix{3,3,Float64,9}(
            (Float64(dot(test_curls[i], trial_curls[j])) for i in 1:3, j in 1:3)...,
        )
        normal_products[index] = dot(nx, ny)
    end
    largest = count == 0 ? 0.0 : Float64(k_max) * maximum(reach)
    largest <= NEAR_STATIC_REAL_BAND_LIMIT || error(
        "The near-field moment cache covers k * reach <= $(NEAR_STATIC_REAL_BAND_LIMIT), but the highest frequency " *
        "and the largest selected pair give $(round(largest; digits=2)). Lower the highest frequency, lower " *
        "near_correction_separation and near_correction_singular_closeness (shorter selected pairs), refine the " *
        "mesh, or turn the static near correction off (near_correction_enabled = false).",
    )
    terms = [near_correction_static_term_count(Float64(k_max) * r) for r in reach]
    offsets = zeros(Int, count)
    total = 0
    for index in 1:count
        offsets[index] = total
        total += NEAR_STATIC_MOMENT_STRIDE * terms[index]
    end
    data = zeros(total)

    tensor_rules = Dict(order => tensor_triangle_rule(Float64, order)
                        for order in (NEAR_STATIC_BAND_TENSOR_CLOSE, NEAR_STATIC_BAND_TENSOR_FAR))
    # Remapped Duffy rules per (order, orientation), from one base set per order.
    duffy_rules = Dict{Tuple{Int,NTuple{5,Int}},DuffyRule{Float64}}()
    duffy_sets = Dict{Int,Any}()
    for pair in pairs
        pair.tier == NEAR_STATIC_TIER_BAND && pair.kind != NEAR_STATIC_KIND_REGULAR || continue
        haskey(duffy_rules, (pair.rule_order, pair.orientation)) && continue
        base, rule_list, rule_indices = get!(duffy_sets, pair.rule_order) do
            (Dict(kind => duffy_rule(Float64, pair.rule_order, kind) for kind in (:coincident, :edge_adjacent, :vertex_adjacent)),
             DuffyRule{Float64}[], Dict{NTuple{5,Int},Int}())
        end
        index = rule_for_singular_orientation!(rule_list, rule_indices, base, near_correction_static_adjacency(pair))
        duffy_rules[(pair.rule_order, pair.orientation)] = rule_list[index]
    end

    # Largest first: tier 1, then tensor 16, Duffy, tensor 8.
    cost(pair) = pair.tier == NEAR_STATIC_TIER_EXACT ? 4 :
        pair.kind != NEAR_STATIC_KIND_REGULAR ? 2 : pair.rule_order == NEAR_STATIC_BAND_TENSOR_CLOSE ? 3 : 1
    order = sortperm(pairs; by=cost, rev=true)
    tier1_time = Threads.Atomic{Float64}(0.0)
    band_time = Threads.Atomic{Float64}(0.0)
    panel_total = Threads.Atomic{Int}(0)
    floor_total = Threads.Atomic{Int}(0)
    unconverged = Threads.Atomic{Int}(0)
    work = function (index)
        pair = pairs[index]
        test, trial, nx, ny, _ = _near_static_pair_faces(mesh, selection, pair)
        started = time()
        moments = if pair.tier == NEAR_STATIC_TIER_EXACT
            result = _near_static_tier1_moments(test, trial, nx, ny, pair.kind, pair.orientation, terms[index];
                tolerance=tolerance, contact_floor=contact_floor, max_panels=max_panels)
            Threads.atomic_add!(panel_total, result.panels)
            Threads.atomic_add!(floor_total, result.floor_limited)
            result.converged || Threads.atomic_add!(unconverged, 1)
            result.moments
        elseif pair.kind == NEAR_STATIC_KIND_REGULAR
            _near_static_tensor_moments(test, trial, nx, ny, tensor_rules[pair.rule_order], terms[index])
        else
            _near_static_duffy_moments(test, trial, nx, ny, duffy_rules[(pair.rule_order, pair.orientation)], terms[index])
        end
        elapsed = time() - started
        Threads.atomic_add!(pair.tier == NEAR_STATIC_TIER_EXACT ? tier1_time : band_time, elapsed)
        copyto!(data, offsets[index] + 1, moments, 1, length(moments))
        return nothing
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads :greedy for index in order
            work(index)
        end
    else
        foreach(work, order)
    end
    return NearCorrectionStaticMoments(
        selection, terms, offsets, data, reach, curl_products, normal_products, Float64(k_max),
        time() - start, tier1_time[], band_time[], panel_total[], floor_total[], unconverged[],
    )
end

_near_static_wavenumber(k::Real) = Float64(k)
_near_static_wavenumber(k::Complex) = ComplexF64(k)

"""The four operator blocks of pair `index` at signed wavenumber `k`.

`k` is the signed (outgoing) wavenumber BEAT's pair kernel takes; a positive
imaginary part damps the waves, as the complex-k formulation does. Returns
(single_layer, double_layer, adjoint_double_layer, hypersingular): the 3x1
S and K' blocks (P1 test, DP0 trial) and the 3x3 D and H blocks (P1 x P1),
as `_beat_cpu_accumulate_pair!` would accumulate them for the same pair.
"""
function near_correction_static_blocks(moments::NearCorrectionStaticMoments, index::Int, k::Number)
    kk = _near_static_wavenumber(k)
    abs(kk) <= moments.k_max * (1 + 1.0e-12) || error(
        "near_correction_static_blocks: |k| = $(abs(kk)) exceeds the cache's k_max = $(moments.k_max).",
    )
    terms = moments.terms[index]
    base = moments.offsets[index]
    data = moments.data
    alpha = complex(1.0, 0.0)
    ik = complex(-imag(kk), real(kk))
    g = zero(MMatrix{3,3,ComplexF64,9})
    d = zero(MMatrix{3,3,ComplexF64,9})
    kp = zero(MVector{3,ComplexF64})
    @inbounds for n in 0:(terms - 1)
        n > 0 && (alpha *= ik / n)
        beta = (n - 1) * alpha
        offset = base + NEAR_STATIC_MOMENT_STRIDE * n
        for i in 1:3
            for j in 1:3
                d[i, j] += beta * data[offset + 3 * (i - 1) + j]
                g[i, j] += alpha * data[offset + 12 + 3 * (i - 1) + j]
            end
            kp[i] += beta * data[offset + 9 + i]
        end
    end
    total = sum(g)
    single = SVector{3,ComplexF64}(g[1, 1] + g[1, 2] + g[1, 3], g[2, 1] + g[2, 2] + g[2, 3], g[3, 1] + g[3, 2] + g[3, 3])
    hyper = SMatrix{3,3,ComplexF64,9}(moments.curl_products[index]) .* total .-
        (kk * kk * moments.normal_products[index]) .* SMatrix{3,3,ComplexF64,9}(g)
    return (
        single_layer=single,
        double_layer=SMatrix{3,3,ComplexF64,9}(d),
        adjoint_double_layer=SVector{3,ComplexF64}(kp),
        hypersingular=hyper,
    )
end
