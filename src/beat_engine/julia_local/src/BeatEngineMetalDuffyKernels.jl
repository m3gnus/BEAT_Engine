# Metal source of the Duffy rules for touching panels (see BeatEngineMetalDuffy.jl). Like the
# reciprocal tiles, macOS compiles it on first use.
#
# The quadrature points and the algebra are `duffy_rule`'s and `_beat_cpu_bm_pair_blocks`'s. Two
# things are arranged differently. The vector between the two points is built from the edges at
# their shared vertex, so nearby points are never subtracted. Its length is xi times a length
# that does not depend on xi, so the sum over xi runs first and needs only exp(i k r).

const _METAL_DUFFY_SOURCE = raw"""
#include <metal_stdlib>
using namespace metal;

// Matches `_MetalDuffyConfig` field for field.
struct Duffy {
    uint pair_count, parts, order, kind;
    float k, inv_k, sx, sy, sz, cx, cy, cz;
    float node[16], weight[16];
};

// Reference coordinates (X, Y) of both points, and their differences, over xi.
struct Place { float2 test, trial, gap; float weight; };

// kind: 1 same panel, 2 shared edge, 3 shared vertex. `a`, `b`, `c` are eta1, eta2, eta3.
inline Place place(uint kind, uint region, float a, float b, float c) {
    const float ab = a * b, abc = ab * c;
    Place p;
    if (kind == 1) {
        if (region < 2) p = {float2(1, 1 - a + ab), float2(1 - abc, 1 - a), float2(-abc, -ab), a * ab};
        else if (region < 4) p = {float2(1, a - ab + abc), float2(1 - ab, a - ab), float2(-ab, -abc), a * ab};
        else p = {float2(1, a - ab), float2(1 - abc, a - abc), float2(-abc, ab * (1 - c)), a * ab};
        if (region & 1) p = {p.trial, p.test, -p.gap, p.weight};
    } else if (kind == 2) {
        const float w = a * a;
        if (region == 0) p = {float2(1, a * c), float2(1 - ab, a * (1 - b)), float2(-ab, 0), w};
        else if (region == 1) p = {float2(1, a), float2(1 - abc, ab * (1 - c)), float2(-abc, 0), w * b};
        else if (region == 2) p = {float2(1 - ab, a * (1 - b)), float2(1, abc), float2(ab, 0), w * b};
        else if (region == 3) p = {float2(1 - abc, ab * (1 - c)), float2(1, a), float2(abc, 0), w * b};
        else p = {float2(1 - abc, a * (1 - b * c)), float2(1, ab), float2(abc, 0), w * b};
    } else {
        if (region == 0) p = {float2(1, a), float2(b, b * c), float2(0), b};
        else p = {float2(b, b * c), float2(1, a), float2(0), b};
    }
    return p;
}

// One pair per SIMD group: its lanes share the (region, eta1, eta2) points.
kernel void duffy_pairs(device float2* lhs [[buffer(0)]], device float2* rhs [[buffer(1)]],
                        device const uint4* pairs [[buffer(2)]], device const float* jacobians [[buffer(3)]],
                        device const float* normal_products [[buffer(4)]], device const float4* vertices [[buffer(5)]],
                        device const float4* normals [[buffer(6)]], device const float4* curls [[buffer(7)]],
                        constant Duffy& t [[buffer(8)]],
                        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint lanes [[threads_per_simdgroup]]) {
    const uint4 pair = pairs[group];
    const uint test = pair.y, trial = pair.z;
    const uint3 m = uint3(pair.w, pair.w >> 2, pair.w >> 4) & 3, n = uint3(pair.w >> 6, pair.w >> 8, pair.w >> 10) & 3;
    const float3 sign = float3(t.sx, t.sy, t.sz);
    const float3 origin = vertices[3 * test + m.x].xyz;
    const float3 e1 = vertices[3 * test + m.y].xyz - origin;
    const float3 e2 = vertices[3 * test + m.z].xyz - vertices[3 * test + m.y].xyz;
    const float3 f1 = (vertices[3 * trial + n.y].xyz - vertices[3 * trial + n.x].xyz) * sign;
    const float3 f2 = (vertices[3 * trial + n.z].xyz - vertices[3 * trial + n.y].xyz) * sign;
    const float3 na = normals[test].xyz, nb = normals[trial].xyz * sign;
    const float scale = t.inv_k * t.k * t.k * normal_products[pair.x];
    const float jacobian = jacobians[pair.x] * 0.07957747154594767f;
    const uint order = t.order, regions = t.kind == 1 ? 6 : t.kind == 2 ? 5 : 2;

    // The distance is xi times a length that does not depend on xi, so the xi sum is taken
    // first, as moments of exp(i k r).
    float4 powers[16];
    for (uint q = 0; q < order; q++) {
        const float x = t.node[q];
        powers[q] = t.weight[q] * x * float4(1, x, x * x, x * x * x);
    }
    float3 re[3] = {}, im[3] = {}, rhs_re = 0, rhs_im = 0;
    float2 green_total = 0;
    for (uint i = lane; i < regions * order * order; i += lanes) {
        const uint region = i / (order * order), ia = (i / order) % order, ib = i % order;
        const float a = t.node[ia], b = t.node[ib], outer = t.weight[ia] * t.weight[ib];
        for (uint ic = 0; ic < order; ic++) {
            const Place p = place(t.kind, region, a, b, t.node[ic]);
            const float3 d = t.kind == 3 ? p.trial.x * f1 + p.trial.y * f2 - p.test.x * e1 - p.test.y * e2
                           : t.kind == 2 ? p.gap.x * e1 + p.trial.y * f2 - p.test.y * e2
                                         : p.gap.x * e1 + p.gap.y * e2;
            const float r2 = dot(d, d);
            if (r2 == 0) continue;
            const float ir = rsqrt(r2), phase = t.k * (r2 * ir);
            float4 c = 0, s = 0;
            for (uint q = 0; q < order; q++) {
                float cosine; const float sine = sincos(phase * t.node[q], cosine);
                c += powers[q] * cosine;
                s += powers[q] * sine;
            }
            const float w = outer * t.weight[ic] * p.weight * ir * jacobian;
            c *= w; s *= w;
            // green[m], grad[m]: weighted sums of G and G' times xi^m.
            const float3 gr = c.yzw, gi = s.yzw;
            const float3 dr = -ir * c.xyz - t.k * gi, di = t.k * gr - ir * s.xyz;
            const float trial_dot = dot(d, nb) * ir, test_dot = -dot(d, na) * ir;
            const float3 ur = -dr * trial_dot + scale * gi, ui = -di * trial_dot - scale * gr;
            const float3 vr = -gr + t.inv_k * (di * test_dot), vi = -gi - t.inv_k * (dr * test_dot);
            const float3 tb = float3(-p.test.x, p.test.x - p.test.y, p.test.y);
            const float3 rb = float3(-p.trial.x, p.trial.x - p.trial.y, p.trial.y);
            // basis = (1, 0, 0) + xi * tb
            rhs_re += tb * vr.y; rhs_re.x += vr.x;
            rhs_im += tb * vi.y; rhs_im.x += vi.x;
            for (uint j = 0; j < 3; j++) {
                const float e = j == 0 ? 1.f : 0.f;
                re[j] += tb * (e * ur.y + rb[j] * ur.z); re[j].x += e * ur.x + rb[j] * ur.y;
                im[j] += tb * (e * ui.y + rb[j] * ui.z); im[j].x += e * ui.x + rb[j] * ui.y;
            }
            green_total += float2(gr.x, gi.x);
        }
    }
    for (uint j = 0; j < 3; j++) { re[j] = simd_sum(re[j]); im[j] = simd_sum(im[j]); }
    rhs_re = simd_sum(rhs_re); rhs_im = simd_sum(rhs_im);
    green_total = simd_sum(green_total);
    if (lane != 0) return;
    const uint stride = t.pair_count * t.parts;
    const float3 curl_sign = float3(t.cx, t.cy, t.cz);
    for (uint j = 0; j < 3; j++) {
        const float3 curl = curls[3 * trial + n[j]].xyz * curl_sign;
        for (uint i = 0; i < 3; i++) {
            const float2 c = dot(curls[3 * test + m[i]].xyz, curl) * (t.inv_k * float2(-green_total.y, green_total.x));
            const uint slot = pair.x + (3 * n[j] + m[i]) * stride;
            lhs[slot] = float2(re[j][i], im[j][i]) + c;
            for (uint part = 1; part < t.parts; part++) lhs[slot + part * t.pair_count] = 0;
        }
        rhs[pair.x + m[j] * stride] = float2(rhs_re[j], rhs_im[j]);
        for (uint part = 1; part < t.parts; part++) rhs[pair.x + m[j] * stride + part * t.pair_count] = 0;
    }
}
"""
