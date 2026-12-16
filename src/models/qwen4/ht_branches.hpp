// Lunamica HT01. Native MLX affine g64 Q6/Q8 and BF16 dense projections.
// Input rows are FP16 and outputs FP32, matching the Qwen4 branch scratch ABI.
// Only non-Q4 models initialize this library. Never allocate expanded weights.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bind.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace q4m {
class HtBranches {
    id<MTLComputePipelineState> vec_ = nil, tiled_ = nil, q8_ = nil, q8_reg_ = nil, vec8_ = nil, gdn_ = nil;
    struct Args {
        uint32_t m, n, k, bits, head, write;
    };
    static constexpr const char* source_ = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Args { uint m, n, k, bits, head, write; };
struct Candidate { uint idx; float val; };
// The shard header can place the data at an odd byte address. Never cast the
// mapped pointer to ushort*. Reconstruct each BF16 from little-endian bytes.
inline float read_bf(const device uchar* ptr, uint i) {
    uint v = uint(ptr[i * 2u]) | (uint(ptr[i * 2u + 1u]) << 8u);
    return as_type<float>(v << 16u);
}

// K is a multiple of 64. Every lane owns two adjacent codes, so the
// little-endian Q6 pair always lies within two bytes, including the last pair.
inline float2 weight_pair(const device uchar* w, const device uchar* scales,
                          const device uchar* biases, uint idx, uint bits) {
    if (bits == 16u) {
        return float2(read_bf(w, idx), read_bf(w, idx + 1u));
    }
    float2 code;
    if (bits == 8u) {
        code = float2(w[idx], w[idx+1u]);
    } else {
        const uint addr = (idx >> 2u) * 3u + ((idx >> 1u) & 1u);
        const uint pair = (uint(w[addr]) | (uint(w[addr+1u]) << 8u)) >> ((idx & 2u) * 2u);
        code = float2(pair & 63u, (pair >> 6u) & 63u);
    }
    return fma(code, float2(read_bf(scales, idx >> 6u)), float2(read_bf(biases, idx >> 6u)));
}

// One SIMD group per output vocabulary column. In head mode emit the same
// 8-column partial maxima ABI as tfc_argmax2, even if the caller skips logits.
kernel void ht_vec(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                   const device uchar* b [[buffer(2)]], const device half* x [[buffer(3)]],
                   device float* y [[buffer(4)]], device Candidate* parts [[buffer(5)]],
                   constant Args& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[8];
    const uint col = tg.x * 8u + sg, row = tg.y;
    float2 acc = 0.0f;
    if (col < p.n) {
        for (uint k=lane*2u; k<p.k; k+=64u) {
            const float2 weight = weight_pair(w,s,b,col*p.k+k,p.bits);
            acc = fma(weight, float2(x[row*p.k+k],x[row*p.k+k+1u]), acc);
        }
    }
    const float val=simd_sum(acc.x+acc.y);
    if (lane==0u) {
        if (p.write && col<p.n) y[row*p.n+col]=val;
        if (p.head) scores[sg]=col<p.n ? val : -INFINITY;
    }
    if (p.head) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0u && lane==0u) {
            Candidate best={0u,-INFINITY};
            for (uint i=0u; i<8u; ++i)
                if (isfinite(scores[i]) && scores[i] > best.val) best=Candidate{tg.x*8u+i,scores[i]};
            parts[tg.y*((p.n+7u)/8u)+tg.x]=best;
        }
    }
}

// 32x32 prefill tile. Keep the unpacked values in threadgroup memory only.
// Four SIMD groups each produce a 16x16 quadrant, including non-aligned tails.
kernel void ht_tiled(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                     const device uchar* b [[buffer(2)]], const device half* x [[buffer(3)]],
                     device float* y [[buffer(4)]], constant Args& p [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float lhs[1024], rhs[1024];
    const uint m0=32u*tg.y, n0=32u*tg.x;
    const uint sm=(sg>>1u)*16u, sn=(sg&1u)*16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k0=0u;k0<p.k;k0+=32u) {
        for (uint t=tid*2u;t<1024u;t+=256u) {
            const uint r=t/32u, k=k0+(t%32u);
            const uint xi=(m0+r)*p.k+k;
            const float2 pair=(n0+r)<p.n ? weight_pair(w,s,b,(n0+r)*p.k+k,p.bits) : float2(0.0f);
            lhs[t]   = m0+r<p.m ? float(x[xi]) : 0.0f;
            lhs[t+1] = m0+r<p.m ? float(x[xi+1]) : 0.0f;
            rhs[t]   = pair.x;
            rhs[t+1] = pair.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk=0u;kk<32u;kk+=8u) {
            simdgroup_float8x8 a[2], v[2];
            for (uint r=0;r<2;r++) {
                simdgroup_load(a[r], lhs+(sm+r*8u)*32u+kk, 32u);
                simdgroup_load(v[r], rhs+(sn+r*8u)*32u+kk, 32u, ulong2(0), true);
            }
            for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
                simdgroup_multiply_accumulate(acc[i][j],a[i],v[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        simdgroup_store(acc[i][j],lhs+(sm+i*8u)*32u+sn+j*8u,32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t=tid;t<1024u;t+=128u) {
        const uint row=m0+t/32u, col=n0+t%32u;
        if (row<p.m && col<p.n) y[row*p.n+col]=lhs[t];
    }
}

// Half an affine group per K step. Each thread decodes eight consecutive Q8
// codes with one BF16 scale and bias. Keep the old FP32 MMA order and stores.
// Packed loads allow unaligned tensors. Only full column tiles enter here.
kernel void ht_q8_prefill(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                          const device uchar* b [[buffer(2)]], const device half* x [[buffer(3)]],
                          device float* y [[buffer(4)]], constant Args& p [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 lhs[256], rhs[256];
    const uint m0=32u*tg.y, n0=32u*tg.x, r=tid/4u, c=(tid%4u)*8u;
    const uint sm=(sg>>1u)*16u, sn=(sg&1u)*16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint k0=0u;k0<p.k;k0+=32u) {
        const uint wi=(n0+r)*p.k+k0+c, xi=min(m0+r,p.m-1u)*p.k+k0+c;
        const float sc=read_bf(s,wi>>6u), bi=read_bf(b,wi>>6u);
        #pragma unroll
        for (uint j=0;j<2;j++) {
            float4 q=float4(*(const device packed_uchar4*)(w+wi+j*4u));
            rhs[tid*2u+j]=fma(q,float4(sc),float4(bi));
            lhs[tid*2u+j]=float4(*(const device packed_half4*)(x+xi+j*4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk=0u;kk<32u;kk+=8u) {
            simdgroup_float8x8 a[2], v[2];
            for (uint i=0;i<2;i++) {
                simdgroup_load(a[i], (threadgroup float*)lhs+(sm+i*8u)*32u+kk, 32u);
                simdgroup_load(v[i], (threadgroup float*)rhs+(sn+i*8u)*32u+kk, 32u, ulong2(0), true);
            }
            for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
                simdgroup_multiply_accumulate(acc[i][j],a[i],v[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        simdgroup_store(acc[i][j],(threadgroup float*)lhs+(sm+i*8u)*32u+sn+j*8u,32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t=tid;t<1024u;t+=128u) {
        const uint row=m0+t/32u, col=n0+t%32u;
        if (row<p.m) y[row*p.n+col]=((threadgroup float*)lhs)[t];
    }
}

// HT33. Each SIMD group covers 64 rows by 8 columns. Form both
// fragments in registers and reuse the two columns' scale and bias over
// the entire quantization group. Keep the FP32 MMA order. The dispatch
// requires full column and K tiles. Clamp the last partial row tile on
// read and predicate the stores. Do not assume alignment of MLX shards.
kernel void ht_q8_reg(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                      const device uchar* b [[buffer(2)]], const device half* x [[buffer(3)]],
                      device float* y [[buffer(4)]], constant Args& p [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BM=64u, BN=32u, SM=1u, SN=4u;
    constexpr uint A=BM/(8*SM), B=BN/(8*SN);
    const uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 2u) & 2u)*2u + (lane & 1u)*2u;
    const uint m0=BM*tg.y+(sg/SN)*(8*A)+fm, n0=BN*tg.x+(sg%SN)*(8*B)+fn;

    simdgroup_float8x8 acc[A][B];
    for (uint i=0;i<A;i++) for (uint j=0;j<B;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    uint ro[A];
    for (uint i=0;i<A;i++) ro[i]=min(m0+i*8u,p.m-1u)*p.k+fn;
    for (uint k0=0u;k0<p.k;k0+=64u) {
        float2 sc[B],bi[B];
        for (uint j=0;j<B;j++) {
            const uint idx=((n0+j*8)*p.k+k0)>>6;
            sc[j]=float2(read_bf(s,idx),read_bf(s,idx+(p.k>>6)));
            bi[j]=float2(read_bf(b,idx),read_bf(b,idx+(p.k>>6)));
        }
        #pragma unroll(8)
        for (uint kk=0u;kk<64u;kk+=8u) {
            simdgroup_float8x8 v[B];
            for (uint j=0;j<B;j++) {
                const uint wi=(n0+j*8)*p.k+k0+kk+fm;
                const float2 q=float2(w[wi],w[wi+p.k]);
                const float2 val=fma(q,sc[j],bi[j]);
                v[j].thread_elements()[0]=val.x;
                v[j].thread_elements()[1]=val.y;
            }
            for (uint i=0;i<A;i++) {
                const float2 h=float2(*(const device packed_half2*)(x+ro[i]+k0+kk));
                simdgroup_float8x8 a;
                a.thread_elements()[0]=h.x; a.thread_elements()[1]=h.y;
                for (uint j=0;j<B;j++) simdgroup_multiply_accumulate(acc[i][j],a,v[j],acc[i][j]);
            }
        }
    }
    for (uint i=0;i<A;i++) if (m0+i*8u<p.m) {
        for (uint j=0;j<B;j++) {
            const uint pos=(m0+i*8u)*p.n+n0+j*8u;
            y[pos]=acc[i][j].thread_elements()[0];
            y[pos+1]=acc[i][j].thread_elements()[1];
        }
    }
}

// One SIMD group per output, four groups per threadgroup. Unroll four
// affine groups without changing any lane's FMA chain or the final reduction.
// Use packed reads so the shard's unaligned byte offsets remain valid.
kernel void ht_vec8(const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]],
                    const device uchar* b [[buffer(2)]], const device half* x [[buffer(3)]],
                    device float* y [[buffer(4)]], constant Args& p [[buffer(6)]],
                    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint col=tg*4u+sg;
    float2 accum=0.f;
    for (uint start=0;start<p.k;start+=256u) {
        #pragma unroll
        for (uint i=0;i<4;i++) {
            const uint k=start+64u*i+lane*2u;
            const float2 v=float2(*(const device packed_half2*)(x+k));
            const uint wi=col*p.k+k;
            const float2 q=float2(*(const device packed_uchar2*)(w+wi));
            const float sc=read_bf(s,wi>>6u), bi=read_bf(b,wi>>6u);
            accum=fma(fma(q,float2(sc),float2(bi)),v,accum);
        }
    }
    const float val=simd_sum(accum.x+accum.y);
    if (lane==0u) y[col]=val;
}

// Two 32x2048 BF16 projections. Supply both scratch arrays in a single
// dispatch, preserving the vector kernel's pair and reduction order.
kernel void ht_gdn_decode(const device uchar* aw [[buffer(0)]], const device uchar* bw [[buffer(1)]],
                          const device half* x [[buffer(2)]], device float* a [[buffer(3)]], device float* b [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint out=tg*2u+sg;
    const uint col=out%32u;
    const device uchar* w=out<32u ? aw : bw;
    device float* y=out<32u ? a : b;
    float2 acc=0.f;
    for (uint start=0;start<2048u;start+=256u) {
        #pragma unroll
        for (uint i=0;i<4;i++) {
            const uint k=start+i*64u+lane*2u, wi=col*2048u+k;
            const float2 h=float2(*(const device packed_half2*)(x+k));
            const float2 weight=float2(read_bf(w,wi),read_bf(w,wi+1u));
            acc=fma(weight,h,acc);
        }
    }
    const float val=simd_sum(acc.x+acc.y);
    if (lane==0u) y[col]=val;
}
)MSL";

public:
    bool use_q8_prefill(uint32_t bits, uint32_t rows, uint32_t cols, bool head) const {
        return q8_ && !head && bits == 8u && rows >= 64u && cols % 32u == 0u;
    }

    bool use_q8_registers(uint32_t bits, uint32_t rows, uint32_t cols, bool head) const {
        return q8_reg_ && rows >= 128u && use_q8_prefill(bits, rows, cols, head);
    }

    bool use_q8_decode(uint32_t bits, uint32_t rows, uint32_t cols, uint32_t width, bool head) const {
        return vec8_ && bits == 8u && rows == 1u && !head && cols % 4u == 0u && width % 256u == 0u;
    }

    void init(id<MTLDevice> dev) {
        if (vec_ && tiled_) return;
        @autoreleasepool {
            NSError* error = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion3_0;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source_]
                                                    options:options error:&error];
            if (!lib) throw std::runtime_error(std::string("qwen4 HT: ") +
                (error ? error.localizedDescription.UTF8String : "Metal library unavailable"));
            auto make = [&](NSString* name, NSUInteger width) {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) throw std::runtime_error("qwen4 HT: missing Metal function");
                NSError* e = nil;
                auto pso = [dev newComputePipelineStateWithFunction:fn error:&e];
                if (!pso) throw std::runtime_error(std::string("qwen4 HT: ") +
                    (e ? e.localizedDescription.UTF8String : "Metal pipeline unavailable"));
                if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < width)
                    throw std::runtime_error("qwen4 HT: unsupported SIMD width or threadgroup limit");
                return pso;
            };
            // The general vector and tiled paths remain mandatory. Failure to
            // create an optional specialization disables only its dependents.
            auto optional = [&](NSString* name, NSUInteger width) -> id<MTLComputePipelineState> {
                try {
                    return make(name, width);
                } catch (const std::runtime_error& e) {
                    std::fprintf(stderr, "[qwen4] optional %s unavailable, retaining dense fallback: %s\n",
                                 name.UTF8String, e.what());
                    return nil;
                }
            };
            vec_ = make(@"ht_vec", 256);
            const char* decode = std::getenv("LUNAMICA_FAST_DECODE");
            if (decode && std::strcmp(decode, "1") == 0)
                vec8_ = optional(@"ht_vec8", 128);
            const char* gdn = std::getenv("LUNAMICA_FAST_GDN");
            if (vec8_ && gdn && std::strcmp(gdn, "1") == 0)
                gdn_ = optional(@"ht_gdn_decode", 64);
            tiled_ = make(@"ht_tiled", 128);
            const char* flag = std::getenv("LUNAMICA_Q8_PREFILL");
            if (flag && std::strcmp(flag, "1") == 0)
                q8_ = optional(@"ht_q8_prefill", 128);
            const char* reg = std::getenv("LUNAMICA_Q8_REG");
            if (q8_ && reg && std::strcmp(reg, "1") == 0)
                q8_reg_ = optional(@"ht_q8_reg", 128);
        }
    }

    template<class Weight>
    bool try_gdn_gates(id<MTLComputeCommandEncoder> enc, const Weight& a, const Weight& b, id x,
                       id out_a, id out_b, uint32_t rows) const {
        if (!gdn_ || rows != 1u) return false;
        const auto fits=[](const auto& v) {
            return v.bits == 16u && !v.experts && v.in == 2048u && v.out == 32u &&
                   v.w.valid() && v.w.dtype == mi::DType::BF16 && v.w.nbytes == 32u*2048u*2u;
        };
        if (!fits(a) || !fits(b)) return false;
        [enc setComputePipelineState:gdn_];
        bind_buffers(enc, {a.w,b.w,x,out_a,out_b});
        [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        return true;
    }

    template<class Weight>
    void encode(id<MTLComputeCommandEncoder> enc, const Weight& w, id x, size_t xo, id y, size_t yo,
                uint32_t rows, id parts = nil, size_t po = 0, bool write = true) const {
        const bool bf = w.bits == 16u;
        const uint64_t elements = uint64_t(w.in) * w.out;
        if (!vec_ || !tiled_ || (w.bits != 6u && w.bits != 8u && !bf) || w.experts || !elements ||
            !rows || (w.in & 63u) || elements > UINT32_MAX || uint64_t(rows)*std::max(w.in,w.out) > UINT32_MAX ||
            w.w.dtype != (bf ? mi::DType::BF16 : mi::DType::U32) || !w.w.valid() ||
            w.w.nbytes != elements*w.bits/8u ||
            (!bf && (w.s.dtype != mi::DType::BF16 || w.b.dtype != mi::DType::BF16 || !w.s.valid() || !w.b.valid() ||
                     w.s.nbytes != elements/32u || w.b.nbytes != elements/32u)) ||
            (!parts && !write))
            throw std::runtime_error("qwen4 HT: invalid dense projection " + std::to_string(w.out) + "x" +
                std::to_string(w.in) + " bits=" + std::to_string(w.bits) + " rows=" + std::to_string(rows) +
                " experts=" + std::to_string(w.experts) + " bytes(w,s,b)=" + std::to_string(w.w.nbytes) + "," +
                std::to_string(w.s.nbytes) + "," + std::to_string(w.b.nbytes) + " alignment=" +
                std::to_string((w.w.offset | w.s.offset | w.b.offset) & 3u) + " ready=" +
                std::to_string(bool(vec_) && bool(tiled_)) + " parts=" + std::to_string(parts != nil) +
                " write=" + std::to_string(write));
        const Args args{rows, w.out, w.in, w.bits, uint32_t(parts != nil), uint32_t(write)};
        const bool tiled = !parts && rows >= 8;
        const bool fast = use_q8_prefill(w.bits, rows, w.out, parts != nil);
        const bool reg = use_q8_registers(w.bits, rows, w.out, parts != nil);
        const bool vec8 = use_q8_decode(w.bits, rows, w.out, w.in, parts != nil);
        const auto compute = reg ? q8_reg_ : (fast ? q8_ : (tiled ? tiled_ : vec_));
        [enc setComputePipelineState:vec8 ? vec8_ : compute];
        bind_buffers(enc, {w.w, bf ? w.w : w.s, bf ? w.w : w.b, {x,xo}, {y,yo}});
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        if (vec8) {
            [enc dispatchThreadgroups:MTLSizeMake(w.out/4u,1,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (reg) {
            [enc dispatchThreadgroups:MTLSizeMake(w.out/32u,(rows+63u)/64u,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (tiled) {
            [enc dispatchThreadgroups:MTLSizeMake((w.out+31u)/32u,(rows+31u)/32u,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else {
            [enc setBuffer:(id<MTLBuffer>)(parts ? parts : y) offset:parts ? po : yo atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.out+7u)/8u,rows,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
    }
};
} // namespace q4m
