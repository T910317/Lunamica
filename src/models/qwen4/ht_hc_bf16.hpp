#pragma once

namespace q4m {

// Raw BF16 views can start between vector boundaries. Expand directly into
// FP32 registers; the model's FP16 activation ABI is independent of W.
inline constexpr char ht_hc_bf16_source[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float4 hc_weight(const device packed_uchar4* w, uint i) {
    const ushort2 lo = as_type<ushort2>(uchar4(w[2*i]));
    const ushort2 hi = as_type<ushort2>(uchar4(w[2*i+1]));
    return as_type<float4>(uint4(ushort4(lo, hi)) << 16u);
}

inline float hc_gate(float x) {
    if (x <= -80.0f) return 0.0f;
    if (x >= 80.0f) return 1.0f;
    return 1.0f / (1.0f + exp(-x));
}

// One threadgroup per down row. Up to four tokens share each weight read.
// Dispatch exactly R rows for the final mixer; only layer mixers append HC.
kernel void ht_hc_down(const device packed_uchar4* w [[buffer(0)]],
                       const device half4* n [[buffer(1)]],
                       device float* a [[buffer(2)]],
                       device float* inj [[buffer(3)]],
                       constant uint4& dims [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
#ifdef HT_HC_SINGLE
    // Specialize bounds only. Preserve the BF16 loads, FP32 lane order,
    // SIMD reductions and the rank vs injection decision, including final.
    constexpr uint HC = 4, R = 256, K4 = 2048, m = 0, rows = 1;
#else
    const uint HC = dims.y, R = dims.z, K4 = HC * dims.x / 4;
    const uint m = 4*tg.y, rows = min(4u, dims.w - m);
#endif
    float4 acc = 0;
    for (uint k = tid; k < K4; k += 256) {
        const float4 v = hc_weight(w, tg.x*K4 + k);
        for (uint i = 0; i < rows; ++i)
            acc[i] += dot(v, float4(n[(m+i)*K4 + k]));
    }
    threadgroup float4 partial[8];
    acc = simd_sum(acc);
    if (lane == 0) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float4 v = simd_sum(lane < 8 ? partial[lane] : float4(0)) / float(HC);
        if (lane < rows) {
            const float z = v[lane];
            if (tg.x < R) a[(m+lane)*R + tg.x] = z * hc_gate(z);
            else inj[(m+lane)*HC + tg.x-R] = 2.0f * hc_gate(z);
        }
    }
}

// One SIMD group per output feature. Reduce each stream's gate over rank,
// then average its gated normalized value over streams.
kernel void ht_hc_up(const device packed_uchar4* w [[buffer(0)]],
                     const device float4* a [[buffer(1)]],
                     const device half* n [[buffer(2)]],
                     device half* x [[buffer(3)]],
                     constant uint4& dims [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
#ifdef HT_HC_SINGLE
    constexpr uint D = 2048, HC = 4, R4 = 64, m = 0, rows = 1;
#else
    const uint D = dims.x, HC = dims.y, R4 = dims.z / 4;
    const uint m = 4*tg.y, rows = min(4u, dims.w - m);
#endif
    const uint d = 8*tg.x + sg;
    float sum = 0;
    for (uint s = 0; s < HC; ++s) {
        const uint row = s*D + d;
        float4 acc = 0;
        for (uint k = lane; k < R4; k += 32) {
            const float4 v = hc_weight(w, row*R4 + k);
            for (uint i = 0; i < rows; ++i)
                acc[i] += dot(v, a[(m+i)*R4 + k]);
        }
        const float4 gate = simd_sum(acc);
        if (lane < rows) sum += hc_gate(gate[lane]) * float(n[(m+lane)*HC*D + row]);
    }
    if (lane < rows) x[(m+lane)*D + d] = half(sum / float(HC));
}
)MSL";

} // namespace q4m
