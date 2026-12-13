#pragma once

namespace q4m {
// FP32 matrix fragments for the BF16 residual mixer. Both projections share
// their 32x32 kernel. Keep the activation, injection and gate ABI unchanged.
inline constexpr char ht_hc_tile_source[] = R"MSL(
#include <metal_simdgroup_matrix>
struct HcFrag { simdgroup_float8x8 c[2][2]; };

template<typename T>
inline void hc_project(const device packed_uchar4* w, const device T* x,
                       uint width, uint rows, uint cols, uint m, uint n,
                       threadgroup float4* lhs, threadgroup float4* rhs,
                       uint tid, uint sg, thread HcFrag& frag) {
    const uint sm=(sg>>1u)*16u, sn=(sg&1u)*16u;
    #pragma unroll
    for(uint i=0;i<2;++i) {
        #pragma unroll
        for(uint j=0;j<2;++j) frag.c[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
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
}

inline uint2 hc_origin(uint sg, uint lane) {
    return uint2((sg>>1u)*16u+((lane>>2u)&4u)+((lane>>1u)&3u),
                 (sg&1u)*16u+((lane>>2u)&2u)*2u+(lane&1u)*2u);
}
kernel void ht_hc_tile_down(const device packed_uchar4* w [[buffer(0)]],
                          const device half* norm [[buffer(1)]], device float* a [[buffer(2)]],
                          device float* inj [[buffer(3)]], constant uint4& dims [[buffer(4)]],
                          constant uint& cols [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 lhs[256],rhs[256];
    const uint d=dims.x, hc=dims.y, rank=dims.z, count=dims.w, m=tg.y*32,n=tg.x*32;
    HcFrag frag;
    hc_project(w,norm,d*hc,count,cols,m,n,lhs,rhs,tid,sg,frag);
    uint2 origin=hc_origin(sg,lane);
    #pragma unroll
    for(uint i=0;i<2;++i) {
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
    threadgroup float4 lhs[256],rhs[256];
    const uint d=dims.x, hc=dims.y, rank=dims.z, count=dims.w, m=tg.y*32,n=tg.x*32;
    uint2 origin=hc_origin(sg,lane);
    float2 sum[2][2]={};
    // Accumulate the four stream contributions in their original order.
    for(uint s=0;s<hc;++s) {
        HcFrag frag;
        hc_project(w,a,rank,count,hc*d,m,s*d+n,lhs,rhs,tid,sg,frag);
        #pragma unroll
        for(uint i=0;i<2;++i) {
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
    for(uint i=0;i<2;++i) {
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
