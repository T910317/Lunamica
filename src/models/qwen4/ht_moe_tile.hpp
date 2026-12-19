#pragma once
// HT04: use the same affine unpack as the scalar mixed kernels. Every SIMD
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

// Same fragment order for BM32 and BM64. Each K step decodes the weights
// once, then applies them to independent eight-row groups.
template<bool GU, bool Shared=false, uint BM32Tiles=4, uint BM64Tiles=8, bool Pair=false>
inline void ht_project(
    const device uchar* gw, const device uchar* gs, const device uchar* gb,
    const device uchar* uw, const device uchar* us, const device uchar* ub,
    const device half2* x, const device uint* sorted, device half2* dst,
    uint4 item, uint M, uint column, uint lane, threadgroup float* g, threadgroup float* u) {
    const uint fm = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fn = ((lane >> 2u) & 2u)*2u + (lane & 1u)*2u;
    const uint width = GU ? D : I, out = GU ? I : D;
#ifdef HT_BM64
    constexpr uint tiles = BM64Tiles;
    constexpr bool sh = Shared;
#else
    constexpr uint tiles = BM32Tiles;
    const bool sh = BM32Tiles==4 && item.x==E;
#endif
    const uint row = (sh ? 0 : item.x*out) + column + lane/4;
    uint inOff[tiles], outOff[tiles];
    simdgroup_float8x8 G[tiles], U[tiles];
    #pragma unroll
    for (uint j=0;j<tiles;++j) {
        G[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        if (GU || Pair) U[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        const uint pos=item.y+min(fm+8*j,item.z-1u);
        // The 64-row sort excludes the shared expert. Shared rows are
        // already ordered as M*K+m and never depend on that sorted tail.
        const uint slot = (tiles == 8 && sh) ? pos : sorted[pos];
        inOff[j]=(GU ? (sh ? slot-M*K : slot/K) : pos)*(width/2);
        outOff[j]=(GU ? pos : slot)*(out/2)+(column+fn)/2;
    }
    for(uint k=0;k<width;k+=64) {
        const uint base=row*width+k+(lane%4)*16;
        put16(g,lane,unpack(gw,gs,gb,base,sh));
        if (GU || Pair) put16(u,lane,unpack(uw,us,ub,base+(Pair ? 8u*width : 0u),sh));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint t=0;t<64;t+=8) {
            simdgroup_float8x8 wg,wu;
            simdgroup_load(wg,g+t,64,ulong2(0),true);
            if (GU || Pair) simdgroup_load(wu,u+t,64,ulong2(0),true);
            #pragma unroll
            for(uint j=0;j<tiles;++j) {
                const float2 v=float2(x[inOff[j]+(k+t+fn)/2]);
                simdgroup_float8x8 a;
                a.thread_elements()[0]=v.x; a.thread_elements()[1]=v.y;
                simdgroup_multiply_accumulate(G[j],a,wg,G[j]);
                if (GU || Pair) simdgroup_multiply_accumulate(U[j],a,wu,U[j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(uint j=0;j<tiles;++j) if (fm+8*j<item.z) {
        float2 v(G[j].thread_elements()[0],G[j].thread_elements()[1]);
        if (GU) {
            const float2 up(U[j].thread_elements()[0],U[j].thread_elements()[1]);
            v=select(float2(0.f), (v/(1.f+precise::exp(-v)))*up, v > -80.f);
        }
        dst[outOff[j]]=half2(v);
        if (Pair) dst[outOff[j]+4]=half2(float2(U[j].thread_elements()[0],U[j].thread_elements()[1]));
    }
}

#if defined(HT35_WIDE) && defined(HT_BM64)
// Only Q6 routed items in the BM64 list reach here. Its remainder is 33..64.
template<bool GU, bool Pair=false>
inline void ht_wide_item(
    const device uchar* gw, const device uchar* gs, const device uchar* gb,
    const device uchar* uw, const device uchar* us, const device uchar* ub,
    const device half2* x, const device uint* sorted, device half2* dst,
    uint4 item, uint M, uint column, uint lane, threadgroup float* g, threadgroup float* u) {
    if (item.z<=40u)
        ht_project<GU,false,4,5,Pair>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
    else if (item.z<=48u)
        ht_project<GU,false,4,6,Pair>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
    else
        ht_project<GU,false,4,7,Pair>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
}
#endif

#if defined(HT35_TAIL) && !defined(HT_BM64)
// Only for routed BM32 items with 1..24 rows. Every lane sees the same
// item, so this choice is uniform and outside all reduction loops.
template<bool GU>
inline void ht_short_item(
    const device uchar* gw, const device uchar* gs, const device uchar* gb,
    const device uchar* uw, const device uchar* us, const device uchar* ub,
    const device half2* x, const device uint* sorted, device half2* dst,
    uint4 item, uint M, uint column, uint lane, threadgroup float* g, threadgroup float* u) {
    if (item.z<=8u)
        ht_project<GU,false,1>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
    else if (item.z<=16u)
        ht_project<GU,false,2>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
    else
        ht_project<GU,false,3>(gw,gs,gb,uw,us,ub,x,sorted,dst,item,M,column,lane,g,u);
}
#endif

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
#if defined(HT35_WIDE) && defined(HT_BM64)
    if (!sh && item.z<=56u) {
        ht_wide_item<true>(gw,gs,gb,uw,us,ub,x,sorted,mid,item,M,tg.x*32+simd*8,lane,slab,slab+512);
        return;
    }
#endif
#if defined(HT35_TAIL) && !defined(HT_BM64)
    if (!sh && item.z<=24u) {
        ht_short_item<true>(gw,gs,gb,uw,us,ub,x,sorted,mid,item,M,tg.x*32+simd*8,lane,slab,slab+512);
        return;
    }
#endif
#ifdef HT_BM64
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
#if defined(HT35_PAIR) && defined(HT_BM64)
    // The host still launches D/32 groups. Each active routed group covers 64
    // channels by reusing each input fragment across two adjacent down tiles.
    threadgroup float4 buf[1024];
    threadgroup float* slab=(threadgroup float*)(buf+simd*256);
    if (!sh) {
        if (tg.x>=D/64u) return;
        const uint col=tg.x*64+simd*16;
#ifdef HT35_WIDE
        if (item.z<=56u) {
            ht_wide_item<false,true>(w,s,b,w,s,b,mid,sorted,slots,item,0,col,lane,slab,slab+512);
            return;
        }
#endif
        ht_project<false,false,4,8,true>(w,s,b,w,s,b,mid,sorted,slots,item,0,col,lane,slab,slab+512);
        return;
    }
#else
    threadgroup float4 buf[512];
    threadgroup float* slab=(threadgroup float*)(buf+simd*128);
#if defined(HT35_WIDE) && defined(HT_BM64)
    if (!sh && item.z<=56u) {
        ht_wide_item<false>(w,s,b,w,s,b,mid,sorted,slots,item,0,tg.x*32+simd*8,lane,slab,slab);
        return;
    }
#endif
#endif
#if defined(HT35_TAIL) && !defined(HT_BM64)
    if (!sh && item.z<=24u) {
        ht_short_item<false>(w,s,b,w,s,b,mid,sorted,slots,item,0,tg.x*32+simd*8,lane,slab,slab);
        return;
    }
#endif
#ifdef HT_BM64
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
