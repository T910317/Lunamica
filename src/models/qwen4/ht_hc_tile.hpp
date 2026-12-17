#pragma once

namespace q4m {
#ifdef HT_HC_STANDALONE
// Synthetic comparisons also check the private FP32 rank buffer before
// the FP16 output conversion. This probe is absent from production.
struct HcTestProbe {
    bool fast = false;
    __weak id<MTLBuffer> rank = nil;
};
inline thread_local HcTestProbe hc_test_probe;
#endif
// Both projections share their FP32 fragments and keep the original gate,
// activation and injection order.
inline constexpr char ht_hc_tile_source[] = R"MSL(
#include <metal_simdgroup_matrix>
#ifdef HT_HC_REG
// Each of two SIMD groups covers 32 rows by 16 columns. No shared
// matrix or barrier is needed between the groups.
constant uint HcRows = 4;
struct HcScratch {};
#else
constant uint HcRows = 2;
struct HcScratch { float4 lhs[256],rhs[256]; };
#endif
struct HcFrag { simdgroup_float8x8 c[HcRows][2]; };

inline uint2 hc_origin(uint sg, uint lane) {
    return uint2((sg>>1u)*16u+((lane>>2u)&4u)+((lane>>1u)&3u),
                 (sg&1u)*16u+((lane>>2u)&2u)*2u+(lane&1u)*2u);
}

template<typename T>
inline void hc_project(const device packed_uchar4* w, const device T* x,
                       uint width, uint rows, uint cols, uint m, uint n,
                       threadgroup HcScratch& scratch,
                       uint tid, uint sg, uint lane, thread HcFrag& frag) {
    #pragma unroll
    for(uint i=0;i<HcRows;++i) {
        #pragma unroll
        for(uint j=0;j<2;++j) frag.c[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
#ifdef HT_HC_REG
    // Direct FP32 fragments. A is a naturally aligned internal scratch
    // matrix, but the mapped BF16 weights may start at an odd byte.
    const uint2 f=hc_origin(0,lane);
    const device packed_uchar2* wp=(const device packed_uchar2*)w;
    uint ro[HcRows];
    #pragma unroll
    for(uint i=0;i<HcRows;++i) ro[i]=min(m+f.x+8*i,rows-1u)*width+f.y;
    for(uint k=0;k<width;k+=32) {
        #pragma unroll
        for(uint t=0;t<32;t+=8) {
            simdgroup_float8x8 v[2];
            #pragma unroll
            for(uint j=0;j<2;++j) {
                // All supported column counts are even. For the last
                // four injection columns, mask complete output pairs.
                const uint r=n+sg*16+f.y+j*8;
                const uint wi=r*width+k+t+f.x;
                const uint u0 = r+1<cols ? uint(as_type<ushort>(uchar2(wp[wi]))) : 0u;
                const uint u1 = r+1<cols ? uint(as_type<ushort>(uchar2(wp[wi+width]))) : 0u;
                v[j].thread_elements()[0]=as_type<float>(u0<<16u);
                v[j].thread_elements()[1]=as_type<float>(u1<<16u);
            }
            #pragma unroll
            for(uint i=0;i<HcRows;++i) {
                const uint off=ro[i]+k+t;
                const float2 h=float2(*(const device vec<T,2>*)(x+off));
                simdgroup_float8x8 a;
                a.thread_elements()[0]=h.x;
                a.thread_elements()[1]=h.y;
                #pragma unroll
                for(uint j=0;j<2;++j)
                    simdgroup_multiply_accumulate(frag.c[i][j],a,v[j],frag.c[i][j]);
            }
        }
    }
#else
    const uint sm=(sg>>1u)*16u, sn=(sg&1u)*16u;
    threadgroup float4* lhs=scratch.lhs;
    threadgroup float4* rhs=scratch.rhs;
    // Width and row starts are multiples of 32. Final down has no extra
    // injection rows. Bound each read, including the last partial output tile.
    for(uint k=0;k<width;k+=32) {
        #pragma unroll
        for(uint t=tid;t<256;t+=128) {
            const uint r=t/8, inner=k+(t%8)*4;
            const uint xi=(m+r)*width+inner;
            lhs[t]=m+r<rows ? float4(x[xi],x[xi+1],x[xi+2],x[xi+3]) : float4(0.f);
            rhs[t]=n+r<cols ? hc_weight(w,((n+r)*width+inner)/4) : float4(0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint t=0;t<32;t+=8) {
            simdgroup_float8x8 a[2],v[2];
            #pragma unroll
            for(uint i=0;i<2;++i) {
                simdgroup_load(a[i],(threadgroup float*)lhs+(sm+i*8)*32+t,32);
                simdgroup_load(v[i],(threadgroup float*)rhs+(sn+i*8)*32+t,32,ulong2(0),true);
            }
            #pragma unroll
            for(uint i=0;i<2;++i) {
                #pragma unroll
                for(uint j=0;j<2;++j)
                    simdgroup_multiply_accumulate(frag.c[i][j],a[i],v[j],frag.c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void ht_hc_tile_down(const device packed_uchar4* w [[buffer(0)]],
                          const device half* norm [[buffer(1)]], device float* a [[buffer(2)]],
                          device float* inj [[buffer(3)]], constant uint4& dims [[buffer(4)]],
                          constant uint& cols [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup HcScratch scratch;
    const uint d=dims.x, hc=dims.y, rank=dims.z, count=dims.w, m=tg.y*32,n=tg.x*32;
#ifdef HT_HC_REG
    if (n+sg*16>=cols) return;
#endif
    HcFrag frag;
    hc_project(w,norm,d*hc,count,cols,m,n,scratch,tid,sg,lane,frag);
    uint2 origin=hc_origin(sg,lane);
    #pragma unroll
    for(uint i=0;i<HcRows;++i) {
        uint r=m+origin.x+i*8;
        if(r>=count)continue;
        #pragma unroll
        for(uint j=0;j<2;++j) {
            #pragma unroll
            for(uint q=0;q<2;++q) {
                uint c=n+origin.y+j*8+q;
                if(c>=cols)continue;
                float v=frag.c[i][j].thread_elements()[q]/float(hc);
                if(c<rank)a[r*rank+c]=v*hc_gate(v);
                else inj[r*hc+c-rank]=2.f*hc_gate(v);
            }
        }
    }
}

kernel void ht_hc_tile_up(const device packed_uchar4* w [[buffer(0)]], const device float* a [[buffer(1)]],
                        const device half* norm [[buffer(2)]], device half* x [[buffer(3)]],
                        constant uint4& dims [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup HcScratch scratch;
    const uint d=dims.x, hc=dims.y, rank=dims.z, count=dims.w, m=tg.y*32,n=tg.x*32;
    uint2 origin=hc_origin(sg,lane);
    float2 sum[HcRows][2]={};
    // Accumulate the four stream contributions in their original order.
    for(uint s=0;s<hc;++s) {
        HcFrag frag;
        hc_project(w,a,rank,count,hc*d,m,s*d+n,scratch,tid,sg,lane,frag);
        #pragma unroll
        for(uint i=0;i<HcRows;++i) {
            const uint r=m+origin.x+i*8;
            if (r>=count) continue;
            #pragma unroll
            for(uint j=0;j<2;++j) {
                const uint idx=(r*hc+s)*d+n+origin.y+j*8;
                sum[i][j]+=float2(hc_gate(frag.c[i][j].thread_elements()[0]),
                                  hc_gate(frag.c[i][j].thread_elements()[1])) *
                           float2(norm[idx],norm[idx+1]);
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<HcRows;++i) {
        const uint r=m+origin.x+i*8;
        if (r>=count) continue;
        #pragma unroll
        for(uint j=0;j<2;++j) {
            const uint idx=r*d+n+origin.y+j*8;
            x[idx]=half(sum[i][j].x/float(hc));
            x[idx+1]=half(sum[i][j].y/float(hc));
        }
    }
}
)MSL";
} // namespace q4m
