#pragma once

#include "metal_ctx.hpp"
#include "ht35_route.hpp"

namespace q4m::moe_detail {

// Compiled only by the optional HT35 path. Native BM64 and BM32 kernels
// remain untouched. Never map or modify a queue-visible buffer on the CPU.
struct Ht35Metal {
    id<MTLComputePipelineState> select = nil, copy = nil;
    id<MTLComputePipelineState> weights = nil, norm = nil;

    // Compile the optional measurement code independently so the default
    // route, census and split pipelines remain unchanged.
    void init_shadow(id<MTLDevice> dev) {
        if (weights && norm) return;
        const char* src = R"MSL(
#include <metal_stdlib>
using namespace metal;
constant uint E = 256, D = 2048;

kernel void ht35_shadow_weights(
    const device uint* counts [[buffer(0)]], const device uint* sorted [[buffer(1)]],
    const device float* wt [[buffer(2)]], device float* out [[buffer(3)]],
    constant uint4& p [[buffer(4)]], uint j [[thread_position_in_grid]]) {
    if (j >= p.y) return;
    const uint count = counts[p.x], offset = counts[E+1+p.x];
    const bool selected = count >= p.z && count <= p.y && j < count;
    out[j] = selected ? wt[sorted[offset+j]] : 0.f;
}

// A single SIMD owns the entire 2,048-channel post-reduction token.
kernel void ht35_reference_norm(
    const device float4* y [[buffer(0)]], device float* out [[buffer(1)]],
    uint m [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float4 sums = 0.f;
    for (uint i=lane; i<D/4; i+=32) {
        const float4 v = y[m*(D/4)+i];
        sums = fma(v,v,sums);
    }
    const float squared = simd_sum((sums.x+sums.y)+(sums.z+sums.w));
    if (!lane) out[m] = squared;
}
)MSL";
        const std::string tag = "ht35_shadow";
        id lib = mi::MetalContext::compile_source_cached(dev, tag, src);
        auto pipeline = [&](const char* name, unsigned threads) {
            id<MTLComputePipelineState> p = mi::MetalContext::pipeline_cached(dev, tag, lib, name);
            if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < threads)
                throw std::runtime_error(std::string("qwen4 moe: invalid shadow pipeline ") + name);
            return p;
        };
        weights = pipeline("ht35_shadow_weights", 128);
        norm = pipeline("ht35_reference_norm", 32);
    }

    void init(id<MTLDevice> dev) {
        if (select && copy) return;
        const char* src = R"MSL(
#include <metal_stdlib>
using namespace metal;
constant uint E = 256, K = 8, D = 2048;

// BM64's sort stores counts and offsets in two E+1 vectors. Discard an
// expert only if its entire bucket fits. Both work lists are disjoint and
// ordered by expert id. Their item.y and sorted[] indices must not move.
kernel void ht35_select(
    const device uint* counts [[buffer(0)]], const device uint* sorted [[buffer(1)]],
    device uint4* items [[buffer(2)]], device uint* nitems [[buffer(3)]],
    device uint* stats [[buffer(4)]], constant uint4& p [[buffer(5)]],
    constant uint2& limits [[buffer(6)]], uint t [[thread_position_in_grid]]) {
    const uint e = p.x, rows = p.y, n = counts[e], off = counts[E+1+e];
    const bool fits = n >= limits.y && n <= rows;
    if (p.w) {
        if (t < E) stats[t] = counts[t];
        if (t < rows) stats[E+t] = (fits && t < n) ? sorted[off+t] : 0xffffffffu;
    }
    if (t >= 2) return;
    const uint length = nitems[t];
    uint drop = 0;
    if (p.z && fits && n) {
        device uint4* list = items + (t ? limits.x : 0);
        // Inspect the actual contiguous run of this expert in each work
        // list. Do not infer the count from a tile-size formula.
        uint lo = 0, hi = length;
        while (lo < hi) {
            const uint mid = (lo + hi) / 2;
            if (list[mid].x < e) lo = mid + 1;
            else hi = mid;
        }
        while (lo+drop < length && list[lo+drop].x == e) ++drop;
        // Relocate only whole items. Each still targets its original rows.
        const uint keep = length - drop;
        for (uint j = 0; j < drop && lo+j < keep; ++j)
            list[lo+j] = list[length-1-j];
        nitems[t] = keep;
    }
    if (p.w == 2) {
        stats[E+rows+t] = drop;
        stats[E+rows+2+t] = length-drop;
    }
}

// mode 0: token-major x -> [channel, row] plane
// mode 1: [channel, row] plane -> original [token*K+k, channel] slots
// mode 2: raw slots -> [row, channel] reference for comparison
// mode 3: scatter only externally published results, rejecting invalid FP16
// ushort preserves every half bit, including subnormal values.
kernel void ht35_copy(
    const device uint* counts [[buffer(0)]], const device uint* sorted [[buffer(1)]],
    const device ushort* src [[buffer(2)]], device ushort* dst [[buffer(3)]],
    constant uint4& p [[buffer(4)]], constant uint2& bounds [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]], constant uint& gain [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
    const uint n = counts[p.x], off = counts[E+1+p.x];
    const uint min_rows = bounds.x, start = bounds.y;
    if (p.w && n < min_rows) return;
    const uint used = n >= min_rows && n <= p.y ? n : 0;
    // Sorted coordinates are global, but each IOSurface starts at row 0.
    // Never access an unsubmitted output block, even after publication.
    if ((p.w == 1 || p.w == 3) && start >= used) return;
    const uint ch = tg.x*16+tid.x, j = start+tg.y*16+tid.y;
    const uint slot = j < used ? sorted[off+j] : 0;
    if (p.w == 2) {
        if (j < p.y) dst[j*D+ch] = j < used ? src[slot*D+ch] : 0;
        return;
    }
    // A retired/failed generation must never consume the previous call's slots
    // or access an IOSurface that Core ML might still be writing.
    if (p.w == 3 && atomic_load_explicit(status,memory_order_relaxed) != 1u) {
        if (j < used) dst[slot*D+ch]=0;
        return;
    }
    const uint plane_row = tg.y*16+tid.x;
    const uint plane_off = (tg.x*16+tid.y)*p.z+plane_row;
    threadgroup ushort tile[16][17];
    if (p.w == 0) {
        tile[tid.y][tid.x] = j < used ? src[(slot/K)*D+ch] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (start+plane_row < p.y) dst[plane_off] = tile[tid.x][tid.y];
    } else {
        tile[tid.x][tid.y] = start+plane_row < used ? src[plane_off] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < used) {
            ushort bits = tile[tid.y][tid.x];
            if (p.w == 3) {
                // Channel zero witnesses one store per distinct row. Single-block
                // heights vary; successive multi-block offsets are always 512.
                // At most 2048 rows, so the counter cannot carry into the mask.
                if (!ch) {
                    const uint mark = (j==start) ? (1u << (16u+start/512u)) : 0u;
                    atomic_fetch_add_explicit(status+2,1u+mark,memory_order_relaxed);
                }
                if ((bits & 0x7c00u)==0x7c00u) {
                    atomic_store_explicit(status+1,1u,memory_order_relaxed);
                    bits=0;
                }
            }
            // Only linear up was scaled. Test for NaN/Inf before inversion.
            if (gain) bits=as_type<ushort>(half(float(as_type<half>(bits)) * (1.0f / float(1u << gain))));
            dst[slot*D+ch] = bits;
        }
    }
}
)MSL";
        const std::string tag = "ht35_counted_rows";
        id lib = mi::MetalContext::compile_source_cached(dev, tag, src);
        auto pipeline = [&](const char* name) {
            id<MTLComputePipelineState> p = mi::MetalContext::pipeline_cached(dev,tag,lib,name);
            if (!p || p.maxTotalThreadsPerThreadgroup < 256)
                throw std::runtime_error(std::string("qwen4 moe: invalid HT35 pipeline ") + name);
            return p;
        };
        select = pipeline("ht35_select");
        copy = pipeline("ht35_copy");
    }
};

} // namespace q4m::moe_detail
