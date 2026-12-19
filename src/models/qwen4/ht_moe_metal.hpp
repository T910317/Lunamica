#pragma once
// Native MLX affine g64 for the Q6 routed / Q8 shared MoE. The FP32 router logits,
// top-k, slot sort and prefill reduction use the existing TFC pipelines.
#include "metal_ctx.hpp"
#include "qwen4_parts.hpp"
#include "ht_moe_tile.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q4m::moe_detail {

struct HtMoe {
    // At 1,536 rows the average routed expert has 48 inputs. Smaller
    // batches can pay for an extra work list with few 64-row tiles.
    static constexpr uint32_t min_tile64_rows = 1536;
    id<MTLComputePipelineState> shared = nil, gu = nil, down = nil, decode = nil;
    id<MTLComputePipelineState> tile_gu = nil, tile_down = nil;
    id<MTLComputePipelineState> tile64_gu = nil, tile64_down = nil;
    bool tail_enabled = false;
    bool wide_enabled = false;
#ifdef HT_MOE_DISPATCH_TEST
    // The synthetic harness can isolate row tiling and down input reuse.
    static inline unsigned wide_features = 3;
#else
    static constexpr unsigned wide_features = 3;
#endif

    static bool tail_requested(const Dims& d, const char* value) {
        return value && !std::strcmp(value,"1") && d.mixed_moe && d.D==2048 && d.I==512 &&
               d.SI==512 && d.E==256 && d.K==8;
    }

    id<MTLComputePipelineState> decode1 = nil;
    uint32_t decode1_threads = 0;

    static uint32_t decode1_requested(const Dims& d, const char* value) {
        if (!value || !d.mixed_moe || d.D != 2048 || d.I != 512 || d.SI != 512 ||
            d.K != 8 || d.E != 256) return 0;
        if (!std::strcmp(value, "64")) return 64;
        if (!std::strcmp(value, "128")) return 128;
        if (!std::strcmp(value, "256")) return 256;
        return 0;
    }

    // One SIMD per output, with 16 input values per lane (I=512). At M=1
    // the slot is exactly k. Preserve the routed FMA chain, then the shared
    // contribution, then the original SIMD reduction and optional injection.
    void prepare_decode1(id<MTLDevice> dev, const Dims& d, const std::string& base) {
        const auto threads = decode1_requested(d, std::getenv("LUNAMICA_HT35_DOWN_TG"));
        if (!threads) return;
        const std::string tag = "ht35_down_" + std::to_string(threads);
        const auto src = base + "\nconstant uint HT35_SIMDS=" + std::to_string(threads / 32u) + "u;\n" + R"MSL(
kernel void ht35_decode1(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    const device half4* mid [[buffer(6)]], const device uint* idx [[buffer(7)]], const device float* wt [[buffer(8)]],
    const device float* sg [[buffer(9)]], device float* y [[buffer(10)]], constant uint2& rt [[buffer(11)]],
    device float* h [[buffer(12)]], const device float* inj [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint out = tg*HT35_SIMDS + simd;
    const uint offset = out*I + lane*16;
    float accum = 0;
    #pragma unroll
    for (uint k=0; k<K; ++k) {
        const Weights packed = unpack(w,s,b,idx[k]*(D*I)+offset,false);
        float v = 0;
        v += dot16(packed,mid + k*(I/4) + lane*4);
        accum = fma(v,wt[k],accum);
    }
    const Weights shared = unpack(sw,ss,sb,offset,true);
    float v = 0;
    v += dot16(shared,mid + K*(I/4) + lane*4);
    const float result = simd_sum(fma(v,sg[0],accum));
    if (!lane) {
        y[out] = result;
        if (rt.y) for (uint j=0; j<HC; ++j) h[j*D+out] += result*inj[j];
    }
}
)MSL";
        try {
            id lib = mi::MetalContext::compile_source_cached(dev, tag, src);
            id<MTLComputePipelineState> p = mi::MetalContext::pipeline_cached(dev, tag, lib, "ht35_decode1");
            if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < threads)
                throw std::runtime_error("unsupported SIMD width or threadgroup size");
            decode1 = p;
            decode1_threads = threads;
            std::fprintf(stderr, "[qwen4] mixed ht35_decode1 M=1 threads=%u\n", threads);
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "[qwen4] ht35_decode1 unavailable, retaining ht_decode: %s\n", e.what());
        }
    }

    void prepare(id<MTLDevice> dev, const Dims& d) {
        if (decode) return;
        static_assert(MOE_BMV == 8 && MOE_DECODE_MAX_ROWS == 8);
        std::string src =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "constant uint D=" + std::to_string(d.D) + "u, I=" + std::to_string(d.I) +
            "u, E=" + std::to_string(d.E) + "u, K=" + std::to_string(d.K) +
            "u, HC=" + std::to_string(d.HC) + "u;\n" + R"HTMSL(
// Use packed loads for mmap'd tensors whose offset is not vector aligned.
// A lane consumes sixteen consecutive values. For Q6 these span exactly
// three 32-bit words. Never read one word past a row or a shard.
inline uint word(const device uchar* p) {
    return as_type<uint>(uchar4(*(const device packed_uchar4*)p));
}
inline float bf(const device uchar* p) {
    return as_type<float>(uint(as_type<ushort>(uchar2(*(const device packed_uchar2*)p))) << 16u);
}
struct Weights { float4 v[4]; };
inline Weights unpack(const device uchar* w, const device uchar* s, const device uchar* b,
                      uint base, bool shared) {
    const float sc = bf(s + (base >> 6u) * 2u);
    const float bi = bf(b + (base >> 6u) * 2u);
    const device uchar* p = w + (shared ? base : (base >> 2u) * 3u);
    Weights result;
    if (shared) {
        #pragma unroll
        for (uint j=0; j<4; ++j)
            result.v[j] = fma(float4(*(const device packed_uchar4*)(p+j*4)), float4(sc), float4(bi));
    } else {
        const uint a=word(p), c=word(p+4), z=word(p+8);
        const uint4 chunks(a, (a>>24u)|(c<<8u), (c>>16u)|(z<<16u), z>>8u);
        #pragma unroll
        for (uint j=0; j<4; ++j) {
            const uint4 q = (uint4(chunks[j]) >> uint4(0,6,12,18)) & 63u;
            result.v[j] = fma(float4(q), float4(sc), float4(bi));
        }
    }
    return result;
}
inline float dot16(thread const Weights& w, const device half4* x) {
    float4 acc = w.v[0] * float4(x[0]);
    #pragma unroll
    for (uint j=1; j<4; ++j) acc = fma(w.v[j],float4(x[j]),acc);
    return (acc.x+acc.y)+(acc.z+acc.w);
}
kernel void ht_shared(const device uchar* w [[buffer(0)]], const device half4* x [[buffer(1)]],
                      device float* sg [[buffer(2)]], uint m [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    float v = 0;
    for (uint i=lane*4; i<D; i+=128) {
        const device uchar* p=w+i*2;
        v += dot(float4(bf(p),bf(p+2),bf(p+4),bf(p+6)), float4(x[(m*D+i)/4]));
    }
    v = simd_sum(v);
    if (!lane) sg[m] = 1.f / (1.f + precise::exp(-v));
}

// Decode uses one slot per grid row. Prefill reuses each unpacked weight
// across up to eight tokens routed to one expert by tfc_moe_sort_bm8.
kernel void ht_gu(
    const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]], const device uchar* gb [[buffer(2)]],
    const device uchar* uw [[buffer(3)]], const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
    const device uchar* sw [[buffer(6)]], const device uchar* ss [[buffer(7)]], const device uchar* sb [[buffer(8)]],
    const device uchar* tw [[buffer(9)]], const device uchar* ts [[buffer(10)]], const device uchar* tb [[buffer(11)]],
    const device half4* x [[buffer(12)]], const device uint* idx [[buffer(13)]], device half* mid [[buffer(14)]],
    const device uint* sorted [[buffer(15)]], const device uint4* items [[buffer(16)]], const device uint* nitems [[buffer(17)]],
    constant uint& M [[buffer(18)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const bool decode = M<=8;
    if (!decode && tg.y>=nitems[0]) return;
    const uint4 item = decode ? uint4(tg.y<M*K ? idx[tg.y] : E,tg.y,1,0) : items[tg.y];
    const bool sh = item.x==E;
    const uint out = tg.x*4 + simd, row = sh ? out : item.x*I + out;
    float gate[8]={}, up[8]={};
    uint offsets[8];
    for (uint r=0; r<item.z; ++r) {
        const uint slot = decode ? item.y : sorted[item.y+r];
        offsets[r] = (sh ? slot-M*K : slot/K) * (D/4);
    }
    for (uint i=lane*16; i<D; i+=512) {
        const uint base = row*D+i;
        const Weights g = unpack(sh?sw:gw,sh?ss:gs,sh?sb:gb,base,sh);
        const Weights u = unpack(sh?tw:uw,sh?ts:us,sh?tb:ub,base,sh);
        for (uint r=0; r<item.z; ++r) {
            const device half4* xp = x + offsets[r] + i/4;
            gate[r] += dot16(g,xp);
            up[r] += dot16(u,xp);
        }
    }
    for (uint r=0; r<item.z; ++r) {
        const float g = simd_sum(gate[r]), u = simd_sum(up[r]);
        if (!lane) mid[(item.y+r)*I+out] = half(g > -80.f ? (g/(1.f+precise::exp(-g)))*u : 0.f);
    }
}

kernel void ht_down(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    const device half4* mid [[buffer(6)]], const device uint* sorted [[buffer(7)]], const device uint4* items [[buffer(8)]],
    const device uint* nitems [[buffer(9)]], device half* slots [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (tg.y>=nitems[0]) return;
    const uint4 item = items[tg.y];
    const bool sh = item.x==E;
    const uint out = tg.x*4 + simd, row = sh ? out : item.x*D + out;
    float acc[8]={};
    for (uint i=lane*16; i<I; i+=512) {
        const Weights v = unpack(sh?sw:w,sh?ss:s,sh?sb:b,row*I+i,sh);
        for (uint r=0; r<item.z; ++r) acc[r] += dot16(v,mid+((item.y+r)*I+i)/4);
    }
    for (uint r=0; r<item.z; ++r) {
        const float v = simd_sum(acc[r]);
        if (!lane) slots[sorted[item.y+r]*D+out] = half(v);
    }
}

// As in the original fast path, accumulate the K routed experts in ascending
// expert ID order followed by the shared expert, then optionally inject into HC.
kernel void ht_decode(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    const device half4* mid [[buffer(6)]], const device uint* idx [[buffer(7)]], const device float* wt [[buffer(8)]],
    const device float* sg [[buffer(9)]], device float* y [[buffer(10)]], constant uint2& rt [[buffer(11)]],
    device float* h [[buffer(12)]], const device float* inj [[buffer(13)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint out = tg.x*4 + simd, m = tg.y;
    float accum=0;
    for (uint k=0; k<=K; ++k) {
        const bool sh = k==K;
        const uint slot = sh ? rt.x*K+m : m*K+k;
        const uint row = sh ? out : idx[slot]*D+out;
        float v=0;
        for (uint i=lane*16; i<I; i+=512) {
            const Weights packed = unpack(sh?sw:w,sh?ss:s,sh?sb:b,row*I+i,sh);
            v += dot16(packed,mid+(slot*I+i)/4);
        }
        accum = fma(v,sh ? sg[m] : wt[slot],accum);
    }
    const float result = simd_sum(accum);
    if (!lane) {
        y[m*D+out]=result;
        if (rt.y) for (uint j=0; j<HC; ++j) h[(m*HC+j)*D+out] += result*inj[m*HC+j];
    }
}
)HTMSL";
        const char* flag = std::getenv("LUNAMICA_MIXED_TILE");
        const bool tile = flag && !std::strcmp(flag,"1");
        if (tile) src += ht_tile_source;
        const std::string tag = tile ? "ht_moe_tile" : "ht_moe";
        id lib = mi::MetalContext::compile_source_cached(dev, tag, src);
        auto pipeline = [&](const std::string& tag, id lib, const char* name) {
            id<MTLComputePipelineState> p = mi::MetalContext::pipeline_cached(dev, tag, lib, name);
            if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)
                throw std::runtime_error(std::string("qwen4 moe: unsupported mixed pipeline ") + name);
            return p;
        };
        auto make = [&](const char* name) { return pipeline(tag, lib, name); };
        shared = make("ht_shared");
        gu = make("ht_gu");
        down = make("ht_down");
        decode = make("ht_decode");
        prepare_decode1(dev, d, src);
        if (tile) {
            tile_gu = make("ht_tile_gu");
            tile_down = make("ht_tile_down");
            if (tail_requested(d,std::getenv("LUNAMICA_HT35_TAIL"))) {
                // Both BM32-only prefill and BM64's short-item list use this pair.
                // Keep both original pipelines if either replacement is unavailable.
                try {
                    const std::string tail_tag = "ht35_moe_tail";
                    id tail_lib = mi::MetalContext::compile_source_cached(dev, tail_tag, "#define HT35_TAIL 1\n" + src);
                    auto tail_gu = pipeline(tail_tag,tail_lib,"ht_tile_gu");
                    auto tail_down = pipeline(tail_tag,tail_lib,"ht_tile_down");
                    tile_gu = tail_gu;
                    tile_down = tail_down;
                    tail_enabled = true;
                    std::fprintf(stderr,"[qwen4] HT35 mixed BM32 routed tiles 8/16/24/32 ready\n");
                } catch (const std::runtime_error& e) {
                    std::fprintf(stderr,"[qwen4] HT35 tail unavailable, retaining BM32: %s\n",e.what());
                }
            }
            const char* fast = std::getenv("LUNAMICA_FAST_MOE");
            if (fast && !std::strcmp(fast, "1") && d.max_rows >= min_tile64_rows &&
                d.D == 2048 && d.I == 512 && d.SI == 512 && d.E == 256 && d.K == 8) {
                // Keep BM32 available for short expert tails and if either
                // optional pipeline cannot be compiled on this device.
                try {
                    const std::string tag64 = "ht_moe_tile64";
                    id lib64 = mi::MetalContext::compile_source_cached(dev, tag64, "#define HT_BM64 1\n" + src);
                    tile64_gu = pipeline(tag64, lib64, "ht_tile_gu");
                    tile64_down = pipeline(tag64, lib64, "ht_tile_down");
                } catch (const std::runtime_error& e) {
                    tile64_gu = tile64_down = nil;
                    std::fprintf(stderr, "[qwen4] mixed BM64 unavailable, retaining BM32: %s\n", e.what());
                }
                if (tile64_gu && tile64_down && tail_requested(d,std::getenv("LUNAMICA_HT35_WIDE"))) {
                    try {
                        const std::string wide_tag = "ht35_moe_wide_" + std::to_string(wide_features);
                        std::string defs = "#define HT_BM64 1\n";
                        if (wide_features & 1u) defs += "#define HT35_WIDE 1\n";
                        if (wide_features & 2u) defs += "#define HT35_PAIR 1\n";
                        id wide_lib = mi::MetalContext::compile_source_cached(dev, wide_tag, defs + src);
                        auto wg = (wide_features & 1u) ? pipeline(wide_tag,wide_lib,"ht_tile_gu") : tile64_gu;
                        auto wd = pipeline(wide_tag,wide_lib,"ht_tile_down");
                        tile64_gu = wg;
                        tile64_down = wd;
                        wide_enabled = true;
                        std::fprintf(stderr,"[qwen4] HT35 routed BM64 wide ready rows=%u paired_down=%u\n",
                                     wide_features & 1u,(wide_features >> 1u) & 1u);
                    } catch (const std::runtime_error& e) {
                        std::fprintf(stderr,"[qwen4] HT35 wide unavailable, retaining BM64: %s\n",e.what());
                    }
                }
            }
        }
    }
};

} // namespace q4m::moe_detail
