#pragma once
// Mixed expert projections use the same affine values as the scalar kernels. Each SIMD
// group owns eight columns. All rows in a tile refer to a single expert.
// FP32 inputs to the multiply and FP32 accumulation; keep both half boundaries.
namespace q4m::moe_detail {
inline constexpr const char* ht_tile_source = R"MSL(
#include <metal_simdgroup_matrix>
inline void put16(threadgroup float* slab, uint lane, Weights v) {
    #pragma unroll
    for (uint j=0; j<4; ++j)
        ((threadgroup float4*)slab)[lane*4+j] = v.v[j];
}

#ifdef HT_MOE_REG
// The row width and every affine group are multiples of 64. For 6-bit
// weights read one complete pair in two bytes. The last pair ends exactly
// at byte 47, including the lane for code 63. Offsets need not be aligned.
template<bool Shared>
inline float2 ht_pair(const device uchar* w, uint offset, uint width) {
    if (Shared) return float2(w[offset],w[offset+width]);
    const uint lo = (offset / 2u) * 3u / 2u;
    // For consecutive groups of four, bit positions in each two-byte load are 0,6,4,10.
    const uint shift = (offset & 1u) * 6u + (offset & 2u) * 2u;
    const auto p = w + lo;
    const uint a = as_type<ushort>(uchar2(*(const device packed_uchar2*)p));
    const uint b = as_type<ushort>(uchar2(*(const device packed_uchar2*)(p+width/4*3)));
    return float2((uint2(a,b) >> shift) & 63u);
}
inline float2 ht_scales(const device uchar* p, uint base, uint width) {
    return float2(bf(p+(base>>5u)),bf(p+((base+width)>>5u)));
}
#endif

// Same fragment order for BM32 and BM64. Each K step decodes the weights
// once, then applies them to four or eight independent groups of rows.
template<bool GU, bool Shared=false>
inline void ht_project(
    const device uchar* gw, const device uchar* gs, const device uchar* gb,
    const device uchar* uw, const device uchar* us, const device uchar* ub,
    const device half2* x, const device uint* sorted, device half2* dst,
    uint4 item, uint M, uint column, uint lane, threadgroup float* g, threadgroup float* u) {
    const uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 2u) & 2u)*2u + (lane & 1u)*2u;
    const uint width = GU ? D : I, out = GU ? I : D;
#ifdef HT_BM64
    constexpr uint tiles = 8;
    constexpr bool sh = Shared;
#else
    constexpr uint tiles = 4;
    const bool sh = item.x==E;
#endif
#ifdef HT_MOE_REG
    const uint row = (sh ? 0 : item.x*out) + column + fn;
#else
    const uint row = (sh ? 0 : item.x*out) + column + lane/4;
#endif
    uint inOff[tiles], outOff[tiles];
    simdgroup_float8x8 G[tiles], U[tiles];
    #pragma unroll
    for (uint j=0;j<tiles;++j) {
        G[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        if (GU) U[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        const uint pos=item.y+min(fm+8*j,item.z-1u);
        // The 64-row sort excludes the shared expert. Shared rows are
        // already ordered as M*K+m and never depend on that sorted tail.
        const uint slot = (tiles == 8 && sh) ? pos : sorted[pos];
        inOff[j]=(GU ? (sh ? slot-M*K : slot/K) : pos)*(width/2);
        outOff[j]=(GU ? pos : slot)*(out/2)+(column+fn)/2;
    }
    for(uint k=0;k<width;k+=64) {
#ifdef HT_MOE_REG
        const uint base=row*width+k;
        const float2 sg=ht_scales(gs,base,width), bg=ht_scales(gb,base,width);
        const float2 su=GU ? ht_scales(us,base,width) : float2(0);
        const float2 bu=GU ? ht_scales(ub,base,width) : float2(0);
#else
        const uint base=row*width+k+(lane%4)*16;
        put16(g,lane,unpack(gw,gs,gb,base,sh));
        if (GU) put16(u,lane,unpack(uw,us,ub,base,sh));
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        #pragma unroll
        for(uint t=0;t<64;t+=8) {
            simdgroup_float8x8 wg,wu;
#ifdef HT_MOE_REG
            const float2 vg=fma(ht_pair<Shared>(gw,base+t+fm,width),sg,bg);
            wg.thread_elements()[0]=vg.x; wg.thread_elements()[1]=vg.y;
            if (GU) {
                const float2 vu=fma(ht_pair<Shared>(uw,base+t+fm,width),su,bu);
                wu.thread_elements()[0]=vu.x; wu.thread_elements()[1]=vu.y;
            }
#else
            simdgroup_load(wg,g+t,64,ulong2(0),true);
            if (GU) simdgroup_load(wu,u+t,64,ulong2(0),true);
#endif
            #pragma unroll
            for(uint j=0;j<tiles;++j) {
                const float2 v=float2(x[inOff[j]+(k+t+fn)/2]);
                simdgroup_float8x8 a;
                a.thread_elements()[0]=v.x; a.thread_elements()[1]=v.y;
                simdgroup_multiply_accumulate(G[j],a,wg,G[j]);
                if (GU) simdgroup_multiply_accumulate(U[j],a,wu,U[j]);
            }
        }
#ifndef HT_MOE_REG
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
    #pragma unroll
    for(uint j=0;j<tiles;++j) if (fm+8*j<item.z) {
        float2 v(G[j].thread_elements()[0],G[j].thread_elements()[1]);
        if (GU) {
            const float2 up(U[j].thread_elements()[0],U[j].thread_elements()[1]);
            v=select(float2(0.f), (v/(1.f+precise::exp(-v)))*up, v > -80.f);
        }
        dst[outOff[j]]=half2(v);
    }
}

kernel void ht_tile_gu(
    const device uchar* gw [[buffer(0)]], const device uchar* gs [[buffer(1)]], const device uchar* gb [[buffer(2)]],
    const device uchar* uw [[buffer(3)]], const device uchar* us [[buffer(4)]], const device uchar* ub [[buffer(5)]],
    const device uchar* sw [[buffer(6)]], const device uchar* ss [[buffer(7)]], const device uchar* sb [[buffer(8)]],
    const device uchar* tw [[buffer(9)]], const device uchar* ts [[buffer(10)]], const device uchar* tb [[buffer(11)]],
    const device half2* x [[buffer(12)]], device half2* mid [[buffer(14)]],
    const device uint* sorted [[buffer(15)]], const device uint4* items [[buffer(16)]], const device uint* nitems [[buffer(17)]],
    constant uint& M [[buffer(18)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (tg.y>=nitems[0]) return;
    const uint4 item = items[tg.y];
    const bool sh = item.x==E;
    threadgroup float4 buf[1024];
    threadgroup float* slab=(threadgroup float*)(buf+simd*256);
#if defined(HT_BM64) || defined(HT_MOE_REG)
    if (sh) {
        ht_project<true,true>(sw,ss,sb,tw,ts,tb,
            x,sorted,mid,item,M,tg.x*32+simd*8,lane,slab,slab+512);
        return;
    }
#endif
    ht_project<true>(sh?sw:gw,sh?ss:gs,sh?sb:gb,sh?tw:uw,sh?ts:us,sh?tb:ub,
        x,sorted,mid,item,M,tg.x*32+simd*8,lane,slab,slab+512);
}

kernel void ht_tile_down(
    const device uchar* w [[buffer(0)]], const device uchar* s [[buffer(1)]], const device uchar* b [[buffer(2)]],
    const device uchar* sw [[buffer(3)]], const device uchar* ss [[buffer(4)]], const device uchar* sb [[buffer(5)]],
    const device half2* mid [[buffer(6)]], const device uint* sorted [[buffer(7)]], const device uint4* items [[buffer(8)]],
    const device uint* nitems [[buffer(9)]], device half2* slots [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (tg.y>=nitems[0]) return;
    const uint4 item = items[tg.y];
    const bool sh = item.x==E;
    threadgroup float4 buf[512];
    threadgroup float* slab=(threadgroup float*)(buf+simd*128);
#if defined(HT_BM64) || defined(HT_MOE_REG)
    if (sh) {
        ht_project<false,true>(sw,ss,sb,w,s,b,
            mid,sorted,slots,item,0,tg.x*32+simd*8,lane,slab,slab);
        return;
    }
#endif
    ht_project<false>(sh?sw:w,sh?ss:s,sh?sb:b,w,s,b,
        mid,sorted,slots,item,0,tg.x*32+simd*8,lane,slab,slab);
}
)MSL";
} // namespace q4m::moe_detail
