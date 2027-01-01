# Metal source of the reciprocal pair tiles (see BeatEngineMetalReciprocal.jl).
#
# macOS compiles this text on first use, so nothing built ahead of time is shipped
# and no developer tools are needed. It lives in a Julia file so that packaging and
# source fingerprints include it like any other engine source.
#
# The algebra is `_metal_fused_pair_blocks_kernel!`'s: -D + (i/k) H for the matrix and
# -S - (i/k) K' for the right-hand side. Swapping the two panels, and applying the
# symmetry reflection to the other one, leaves every distance unchanged, so Green's
# function is evaluated once for both directions. The double layer and its adjoint
# trade places; no symmetry of the assembled system is assumed.
#
# Scratch holds 12 slots per panel pair: the 3x3 matrix block, column-major, then the
# three right-hand-side coefficients. Each slot is a float4: the forward value (test
# panel in tile A, trial in tile B) in xy, the reverse one in zw.

const _METAL_RECIPROCAL_SOURCE = raw"""
#include <metal_stdlib>
using namespace metal;

// Matches `_MetalTileConfig` field for field.
struct Tile {
    uint size, a0, b0, faces, skip, add;
    float k, inv_k, sx, sy, sz, cx, cy, cz;
    float rule[18];
    uint a_nodes, b_nodes, p1_count, drive_count, dp0_count;
};

inline float3 basis(constant Tile& t, uint point) {
    float u = t.rule[point], v = t.rule[point + 6];
    return float3(1 - u - v, u, v);
}

inline bool listed(uint test, uint trial, device const int* offsets, device const int* trials) {
    for (int i = offsets[test] - 1; i < offsets[test + 1] - 1; i++)
        if (trials[i] == int(trial + 1)) return true;
    return false;
}

inline void store(device float4* p, uint slot, float4 value, bool add) {
    p[slot] = add ? p[slot] + value : value;
}

// IDENTITY: no reflection. DRIVEN: a panel of either tile has a source, so the
// right-hand-side coefficients are needed.
template <bool IDENTITY, bool DRIVEN>
inline void pair_blocks(device float4* blocks, device const float4* points, device const float4* normals,
                        device const float* areas, device const float4* curls, device const int* faces,
                        device const int* elements, device const int* offsets, device const int* trials,
                        constant Tile& t, uint2 id) {
    // A tile paired with itself needs one triangle of its pairs.
    if (t.a0 == t.b0 && id.x > id.y) return;
    const uint a = elements[t.a0 + id.x] - 1, b = elements[t.b0 + id.y] - 1;
    const uint stride = t.size * t.size;
    device float4* p = blocks + id.x + t.size * id.y;

    // Pairs the singular pass owns contribute nothing here.
    bool skip_forward = false, skip_reverse = false;
    if (t.skip == 0) {
        int3 v = int3(faces[a], faces[a + t.faces], faces[a + 2 * t.faces]);
        skip_forward = skip_reverse =
            any(v == faces[b]) || any(v == faces[b + t.faces]) || any(v == faces[b + 2 * t.faces]);
    } else if (t.skip == 1) {
        skip_forward = listed(a, b, offsets, trials);
        skip_reverse = listed(b, a, offsets, trials);
    }
    if (skip_forward && skip_reverse) {
        if (!t.add)
            for (uint i = 0; i < (DRIVEN ? 12 : 9); i++) p[i * stride] = 0;
        return;
    }

    const float3 sign = IDENTITY ? float3(1) : float3(t.sx, t.sy, t.sz);
    const float3 curl_sign = IDENTITY ? float3(1) : float3(t.cx, t.cy, t.cz);
    const float3 na = normals[a].xyz, nb = normals[b].xyz * sign;
    const float scale = t.inv_k * t.k * t.k * dot(na, nb);
    const float jacobian = 4 * areas[a] * areas[b];
    float3 forward_re[3] = {}, forward_im[3] = {}, reverse_re[3] = {}, reverse_im[3] = {};
    float3 rhs_a_re = 0, rhs_a_im = 0, rhs_b_re = 0, rhs_b_im = 0;
    float2 green_total = 0;
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < 6; i++) {
        const float3 x = points[6 * a + i].xyz;
        const float3 u = basis(t, i);
        float3 dr = 0, di = 0, er = 0, ei = 0;
        float2 single = 0, adjoint = 0;
        #pragma unroll
        for (uint j = 0; j < 6; j++) {
            const float3 d = points[6 * b + j].xyz * sign - x;
            const float r2 = dot(d, d);
            // Coincident points contribute zero.
            const float ir = select(0.f, rsqrt(select(1.f, r2, r2 > 0.f)), r2 > 0.f);
            const float phase = t.k * (r2 * ir);
            const float2 g = float2(cos(phase), sin(phase)) *
                             (ir * 0.07957747154594767f * (jacobian * t.rule[i + 12] * t.rule[j + 12]));
            const float2 dg = float2(-g.x * ir - g.y * t.k, g.x * t.k - g.y * ir);
            const float2 da = dg * (-dot(d, na) * ir), db = dg * (dot(d, nb) * ir);
            const float3 w = basis(t, j);
            single += g;
            dr += w * (-db.x + scale * g.y);
            di += w * (-db.y - scale * g.x);
            er += w * (-da.x + scale * g.y);
            ei += w * (-da.y - scale * g.x);
            if (DRIVEN) {
                adjoint += da;
                rhs_b_re += w * (-g.x + t.inv_k * db.y);
                rhs_b_im += w * (-g.y - t.inv_k * db.x);
            }
        }
        green_total += single;
        if (DRIVEN) {
            rhs_a_re += u * (-single.x + t.inv_k * adjoint.y);
            rhs_a_im += u * (-single.y - t.inv_k * adjoint.x);
        }
        #pragma unroll
        for (uint j = 0; j < 3; j++) {
            forward_re[j] += u * dr[j];
            forward_im[j] += u * di[j];
            reverse_re[j] += u * er[j];
            reverse_im[j] += u * ei[j];
        }
    }
    #pragma unroll
    for (uint j = 0; j < 3; j++) {
        const float3 curl_b = curls[3 * b + j].xyz * curl_sign;
        #pragma unroll
        for (uint i = 0; i < 3; i++) {
            const float2 c = dot(curls[3 * a + i].xyz, curl_b) * (t.inv_k * float2(-green_total.y, green_total.x));
            store(p, (3 * j + i) * stride,
                  float4(skip_forward ? float2(0) : float2(forward_re[j][i], forward_im[j][i]) + c,
                         skip_reverse ? float2(0) : float2(reverse_re[j][i], reverse_im[j][i]) + c),
                  t.add);
        }
        if (DRIVEN)
            store(p, (9 + j) * stride,
                  float4(skip_forward ? float2(0) : float2(rhs_a_re[j], rhs_a_im[j]),
                         skip_reverse ? float2(0) : float2(rhs_b_re[j], rhs_b_im[j])),
                  t.add);
    }
}

#define PAIR_KERNEL(name, IDENTITY, DRIVEN)                                                                  \
    kernel void name(device float4* blocks [[buffer(0)]], device const float4* points [[buffer(1)]],         \
                     device const float4* normals [[buffer(2)]], device const float* areas [[buffer(3)]],    \
                     device const float4* curls [[buffer(4)]], device const int* faces [[buffer(5)]],        \
                     device const int* elements [[buffer(6)]], device const int* offsets [[buffer(7)]],      \
                     device const int* trials [[buffer(8)]], constant Tile& t [[buffer(9)]],                 \
                     uint2 id [[thread_position_in_grid]]) {                                                 \
        pair_blocks<IDENTITY, DRIVEN>(blocks, points, normals, areas, curls, faces, elements, offsets,       \
                                      trials, t, id);                                                        \
    }
PAIR_KERNEL(quiet_identity, true, false)
PAIR_KERNEL(quiet_image, false, false)
PAIR_KERNEL(driven_identity, true, true)
PAIR_KERNEL(driven_image, false, true)

// The value for test panel `row`, trial panel `column` (positions inside their tiles).
// `corner` is the slot for the forward order, `flipped` for the pair stored the other way round.
inline float2 directed(device const float4* p, constant Tile& t, uint reverse, uint row, uint column,
                       uint corner, uint flipped) {
    const bool flip = t.a0 == t.b0 ? row > column : reverse != 0;
    const float4 value = p[(flip ? column + t.size * row : row + t.size * column) +
                           (flip ? flipped : corner) * t.size * t.size];
    return flip ? value.zw : value.xy;
}

// Matrix entries with the rows of tile A and the columns of tile B, or the other way with `reverse`.
kernel void gather_matrix(device const float4* p [[buffer(0)]], device float2* matrix [[buffer(1)]],
                          device const int* nodes [[buffer(2)]], device const int* offsets [[buffer(3)]],
                          device const int* incident [[buffer(4)]], constant Tile& t [[buffer(5)]],
                          constant uint& reverse [[buffer(6)]], uint2 id [[thread_position_in_grid]]) {
    const uint a = t.a_nodes + id.x, b = t.b_nodes + id.y;
    const uint row = reverse ? b : a, column = reverse ? a : b;
    float2 sum = 0;
    for (int i = offsets[row] - 1; i < offsets[row + 1] - 1; i++) {
        const uint u = incident[i], l = (u & 3) - 1;
        for (int j = offsets[column] - 1; j < offsets[column + 1] - 1; j++) {
            const uint v = incident[j], r = (v & 3) - 1;
            sum += directed(p, t, reverse, u >> 2, v >> 2, 3 * r + l, 3 * l + r);
        }
    }
    matrix[nodes[row] - 1 + t.p1_count * (nodes[column] - 1)] += sum;
}

// Right-hand-side partials, one per (row, trial position in its tile, drive), summed by
// `_metal_fused_rhs_reduce_kernel!` once every tile is done.
kernel void gather_rhs(device const float4* p [[buffer(0)]], device float2* partial [[buffer(1)]],
                       device const int* nodes [[buffer(2)]], device const int* offsets [[buffer(3)]],
                       device const int* incident [[buffer(4)]], constant Tile& t [[buffer(5)]],
                       constant uint& reverse [[buffer(6)]], device const int* elements [[buffer(7)]],
                       device const int* element_dp0 [[buffer(8)]], device const float2* q [[buffer(9)]],
                       uint2 id [[thread_position_in_grid]]) {
    const uint row = (reverse ? t.b_nodes : t.a_nodes) + id.x;
    const uint source = element_dp0[elements[(reverse ? t.a0 : t.b0) + id.y] - 1] - 1;
    bool driven = false;
    for (uint drive = 0; drive < t.drive_count; drive++) driven |= any(q[source + t.dp0_count * drive] != 0.f);
    if (!driven) return;
    float2 sum = 0;
    for (int i = offsets[row] - 1; i < offsets[row + 1] - 1; i++) {
        const uint u = incident[i], slot = 9 + (u & 3) - 1;
        sum += directed(p, t, reverse, u >> 2, id.y, slot, slot);
    }
    for (uint drive = 0; drive < t.drive_count; drive++) {
        const float2 v = q[source + t.dp0_count * drive];
        partial[nodes[row] - 1 + t.p1_count * (id.y + t.size * drive)] += v.x * sum + v.y * float2(-sum.y, sum.x);
    }
}

// Both directions of a tile pair at once. Only for tiles that share no node: then every
// matrix entry has exactly one writer. `rows` and `columns` are `_metal_tile_slots`.
kernel void gather_both(device const float4* p [[buffer(0)]], device float2* matrix [[buffer(1)]],
                        device const int* nodes [[buffer(2)]], device const uint* rows [[buffer(3)]],
                        device const uint* columns [[buffer(4)]], constant Tile& t [[buffer(5)]],
                        uint2 id [[thread_position_in_grid]]) {
    const uint a = t.a_nodes + id.x, b = t.b_nodes + id.y;
    const uint row = nodes[a] - 1, column = nodes[b] - 1;
    const uint column_start = columns[2 * b], column_stop = columns[2 * b + 1];
    float4 sum = 0;
    for (uint i = rows[2 * a]; i < rows[2 * a + 1]; i++) {
        const uint slot = rows[i];
        for (uint j = column_start; j < column_stop; j++) sum += p[slot + columns[j]];
    }
    matrix[row + t.p1_count * column] += sum.xy;
    matrix[column + t.p1_count * row] += sum.zw;
}
"""
