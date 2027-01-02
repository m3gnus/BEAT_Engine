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
#
# `pair_blocks` applies the 6-point rule to every pair. `panel_blocks` then adds the correction
# of a pair with a large panel: its finer rules minus the 6-point rule. Both use the same
# functions for the pair's points and its slots. The stock correction is
# `_metal_large_panel_blocks_kernel!`; the tests hold the two to each other.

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

inline float3 basis(float u, float v) { return float3(1 - u - v, u, v); }
inline float3 basis(constant Tile& t, uint point) { return basis(t.rule[point], t.rule[point + 6]); }

inline bool listed(uint test, uint trial, device const int* offsets, device const int* trials) {
    for (int i = offsets[test] - 1; i < offsets[test + 1] - 1; i++)
        if (trials[i] == int(trial + 1)) return true;
    return false;
}

inline void store(device float4* p, uint slot, float4 value, bool add) {
    p[slot] = add ? p[slot] + value : value;
}

// Pairs the singular pass owns contribute nothing here: (forward, reverse).
inline bool2 skipped(uint a, uint b, device const int* faces, device const int* offsets, device const int* trials,
                     constant Tile& t) {
    if (t.skip == 0) {
        const int3 v = int3(faces[a], faces[a + t.faces], faces[a + 2 * t.faces]);
        return bool2(any(v == faces[b]) || any(v == faces[b + t.faces]) || any(v == faces[b + 2 * t.faces]));
    }
    return t.skip == 1 ? bool2(listed(a, b, offsets, trials), listed(b, a, offsets, trials)) : bool2(false);
}

// What every pair of points of two panels shares.
struct Pair {
    float3 sign, curl_sign, na, nb;
    float scale, jacobian;
};

inline Pair panel_pair(uint a, uint b, float3 sign, float3 curl_sign, device const float4* normals,
                       device const float* areas, constant Tile& t) {
    const float3 na = normals[a].xyz, nb = normals[b].xyz * sign;
    return {sign, curl_sign, na, nb, t.inv_k * t.k * t.k * dot(na, nb), 4 * areas[a] * areas[b]};
}

// Sums over the points of panel B, for one point of panel A.
struct Row {
    float3 dr, di, er, ei;
    float2 single, adjoint;
};

struct Sums {
    float3 forward_re[3], forward_im[3], reverse_re[3], reverse_im[3];
    float3 rhs_a_re, rhs_a_im, rhs_b_re, rhs_b_im;
    float2 green;
};

// DRIVEN: a panel of either tile has a source, so the right-hand-side coefficients are needed.
// `d` goes from the point of A to the reflected point of B, whose basis functions are `w`.
template <bool DRIVEN>
inline void add_point(thread Row& row, thread Sums& s, float3 d, float3 w, float weight, thread const Pair& q,
                      constant Tile& t) {
    const float r2 = dot(d, d);
    // Coincident points contribute zero.
    const float ir = select(0.f, rsqrt(select(1.f, r2, r2 > 0.f)), r2 > 0.f);
    const float phase = t.k * (r2 * ir);
    const float2 g = float2(cos(phase), sin(phase)) * (ir * 0.07957747154594767f * weight);
    const float2 dg = float2(-g.x * ir - g.y * t.k, g.x * t.k - g.y * ir);
    const float2 da = dg * (-dot(d, q.na) * ir), db = dg * (dot(d, q.nb) * ir);
    row.single += g;
    row.dr += w * (-db.x + q.scale * g.y);
    row.di += w * (-db.y - q.scale * g.x);
    row.er += w * (-da.x + q.scale * g.y);
    row.ei += w * (-da.y - q.scale * g.x);
    if (DRIVEN) {
        row.adjoint += da;
        s.rhs_b_re += w * (-g.x + t.inv_k * db.y);
        s.rhs_b_im += w * (-g.y - t.inv_k * db.x);
    }
}

template <bool DRIVEN>
inline void add_row(thread Sums& s, thread const Row& row, float3 u, constant Tile& t) {
    s.green += row.single;
    if (DRIVEN) {
        s.rhs_a_re += u * (-row.single.x + t.inv_k * row.adjoint.y);
        s.rhs_a_im += u * (-row.single.y - t.inv_k * row.adjoint.x);
    }
    #pragma unroll
    for (uint j = 0; j < 3; j++) {
        s.forward_re[j] += u * row.dr[j];
        s.forward_im[j] += u * row.di[j];
        s.reverse_re[j] += u * row.er[j];
        s.reverse_im[j] += u * row.ei[j];
    }
}

template <bool DRIVEN>
inline void store_pair(device float4* p, thread const Sums& s, uint a, uint b, bool2 skip, thread const Pair& q,
                       device const float4* curls, constant Tile& t) {
    const uint stride = t.size * t.size;
    #pragma unroll
    for (uint j = 0; j < 3; j++) {
        const float3 curl_b = curls[3 * b + j].xyz * q.curl_sign;
        #pragma unroll
        for (uint i = 0; i < 3; i++) {
            const float2 c = dot(curls[3 * a + i].xyz, curl_b) * (t.inv_k * float2(-s.green.y, s.green.x));
            store(p, (3 * j + i) * stride,
                  float4(skip.x ? float2(0) : float2(s.forward_re[j][i], s.forward_im[j][i]) + c,
                         skip.y ? float2(0) : float2(s.reverse_re[j][i], s.reverse_im[j][i]) + c),
                  t.add);
        }
        if (DRIVEN)
            store(p, (9 + j) * stride,
                  float4(skip.x ? float2(0) : float2(s.rhs_a_re[j], s.rhs_a_im[j]),
                         skip.y ? float2(0) : float2(s.rhs_b_re[j], s.rhs_b_im[j])),
                  t.add);
    }
}

// IDENTITY: no reflection.
template <bool IDENTITY, bool DRIVEN>
inline void pair_blocks(device float4* blocks, device const float4* points, device const float4* normals,
                        device const float* areas, device const float4* curls, device const int* faces,
                        device const int* elements, device const int* offsets, device const int* trials,
                        constant Tile& t, uint2 id) {
    // A tile paired with itself needs one triangle of its pairs.
    if (t.a0 == t.b0 && id.x > id.y) return;
    const uint a = elements[t.a0 + id.x] - 1, b = elements[t.b0 + id.y] - 1;
    device float4* p = blocks + id.x + t.size * id.y;
    const bool2 skip = skipped(a, b, faces, offsets, trials, t);
    if (all(skip)) {
        if (!t.add)
            for (uint i = 0; i < (DRIVEN ? 12 : 9); i++) p[i * t.size * t.size] = 0;
        return;
    }

    const Pair q = panel_pair(a, b, IDENTITY ? float3(1) : float3(t.sx, t.sy, t.sz),
                              IDENTITY ? float3(1) : float3(t.cx, t.cy, t.cz), normals, areas, t);
    Sums s = {};
    #pragma clang loop unroll(disable)
    for (uint i = 0; i < 6; i++) {
        const float3 x = points[6 * a + i].xyz;
        Row row = {};
        #pragma unroll
        for (uint j = 0; j < 6; j++)
            add_point<DRIVEN>(row, s, points[6 * b + j].xyz * q.sign - x, basis(t, j),
                              q.jacobian * t.rule[i + 12] * t.rule[j + 12], q, t);
        add_row<DRIVEN>(s, row, basis(t, i), t);
    }
    store_pair<DRIVEN>(p, s, a, b, skip, q, curls, t);
}

// Adds `sign` times the sum over one range of points of each panel (first and last, from one).
template <bool DRIVEN>
inline void add_points(thread Sums& s, device const float4* points, device const float4* coords, int2 as, int2 bs,
                       float sign, thread const Pair& q, constant Tile& t) {
    for (int i = as.x - 1; i < as.y; i++) {
        const float3 x = points[i].xyz;
        const float weight = sign * q.jacobian * points[i].w;
        Row row = {};
        for (int j = bs.x - 1; j < bs.y; j++)
            add_point<DRIVEN>(row, s, points[j].xyz * q.sign - x, basis(coords[j].x, coords[j].y),
                              weight * points[j].w, q, t);
        add_row<DRIVEN>(s, row, basis(coords[i].x, coords[i].y), t);
    }
}

// `points` and `coords` are `MetalLargePanelTables`'; `ranges` holds each panel's fine points, then its
// base points. The launch covers part of the tile pair, from `first`. Small panels have equal ranges.
template <bool DRIVEN>
inline void panel_blocks(device float4* blocks, device const float4* points, device const float4* normals,
                         device const float* areas, device const float4* curls, device const int* faces,
                         device const int* elements, device const int* offsets, device const int* trials,
                         constant Tile& t, device const float4* coords, device const int4* ranges, uint2 id) {
    if (t.a0 == t.b0 && id.x > id.y) return;
    const uint a = elements[t.a0 + id.x] - 1, b = elements[t.b0 + id.y] - 1;
    const int4 ra = ranges[a], rb = ranges[b];
    if (ra.x == ra.z && rb.x == rb.z) return;
    const bool2 skip = skipped(a, b, faces, offsets, trials, t);
    if (all(skip)) return;
    const Pair q = panel_pair(a, b, float3(t.sx, t.sy, t.sz), float3(t.cx, t.cy, t.cz), normals, areas, t);
    Sums s = {};
    add_points<DRIVEN>(s, points, coords, ra.xy, rb.xy, 1, q, t);
    add_points<DRIVEN>(s, points, coords, ra.zw, rb.zw, -1, q, t);
    store_pair<DRIVEN>(blocks + id.x + t.size * id.y, s, a, b, skip, q, curls, t);
}

#define PAIR_ARGUMENTS                                                                                       \
    device float4* blocks [[buffer(0)]], device const float4* points [[buffer(1)]],                          \
    device const float4* normals [[buffer(2)]], device const float* areas [[buffer(3)]],                     \
    device const float4* curls [[buffer(4)]], device const int* faces [[buffer(5)]],                         \
    device const int* elements [[buffer(6)]], device const int* offsets [[buffer(7)]],                       \
    device const int* trials [[buffer(8)]], constant Tile& t [[buffer(9)]]
#define PAIR_KERNEL(name, IDENTITY, DRIVEN)                                                                  \
    kernel void name(PAIR_ARGUMENTS, uint2 id [[thread_position_in_grid]]) {                                 \
        pair_blocks<IDENTITY, DRIVEN>(blocks, points, normals, areas, curls, faces, elements, offsets,       \
                                      trials, t, id);                                                        \
    }
PAIR_KERNEL(quiet_identity, true, false)
PAIR_KERNEL(quiet_image, false, false)
PAIR_KERNEL(driven_identity, true, true)
PAIR_KERNEL(driven_image, false, true)
#define PANEL_KERNEL(name, DRIVEN)                                                                           \
    kernel void name(PAIR_ARGUMENTS, device const float4* coords [[buffer(10)]],                             \
                     device const int4* ranges [[buffer(11)]], constant uint2& first [[buffer(12)]],         \
                     uint2 id [[thread_position_in_grid]]) {                                                 \
        panel_blocks<DRIVEN>(blocks, points, normals, areas, curls, faces, elements, offsets, trials, t,     \
                             coords, ranges, first + id);                                                    \
    }
PANEL_KERNEL(quiet_panels, false)
PANEL_KERNEL(driven_panels, true)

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
