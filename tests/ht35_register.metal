// Synthetic HT35 prefill probe. Insert after the regular packed word/bf helpers.
#include <metal_simdgroup_matrix>

struct QPair {
    float2 scale, bias;
#ifdef Q6_QUARTET
    const device uchar* data;
    uint shift;
#else
    uint a, c, z, h;
#endif
};

template<bool Shared>
inline QPair read_group(const device uchar* w, const device uchar* s, const device uchar* b,
                        uint row0, uint width, uint k, uint lane, uint fn) {
    // Lane 4*n+q owns exactly the 16 values of column n and K quarter q.
    const uint group = ((row0+fn)*width+k)>>6;
    const uint next = group + width/64;
    QPair r;
    r.scale = float2(bf(s+2*group),bf(s+2*next));
    r.bias = float2(bf(b+2*group),bf(b+2*next));
#ifdef Q6_QUARTET
    // Each lane reads a quartet per 16 K step. For Q6 load the final
    // quartet one byte early and drop that byte, even on the final row.
    const uint base = (row0+lane/4)*width + k + (lane%4)*4;
    const uint back = uint(!Shared && lane%4==3u);
    r.data = w + (Shared ? base : (base>>2)*3) - back;
    r.shift=8*back;
#else
    const uint base = (row0+lane/4)*width + k + (lane%4)*16;
    const device uchar* p = w + (Shared ? base : (base>>2)*3);
    r.a=word(p); r.c=word(p+4); r.z=word(p+8);
    r.h=0;
    if (Shared) r.h=word(p+12);
#endif
    return r;
}

inline uint2 transpose_pair(uint x, ushort source) {
    return uint2(simd_shuffle(x,source), simd_shuffle(x,ushort(source+4)));
}

template<bool Shared>
inline float4 fragments(thread const QPair& r, uint fm, uint fn, uint q) {
#ifdef Q6_QUARTET
    const uint x = word(r.data + q*(Shared ? 16u : 12u)) >> r.shift;
    const ushort source = ushort(fn*4 + fm/4);
    const uint shift = (fm&3)*(Shared ? 8u : 6u);
    const uint mask = Shared ? 255u : 63u;
    const uint2 lo=(transpose_pair(x,source)>>shift)&mask;
    const uint2 hi=(transpose_pair(x,ushort(source+2))>>shift)&mask;
#else
    const ushort source=ushort(fn*4+q);
    // Each source supplies the compressed row for one output column.
    // Slice the two K fragments in the original [0..7], [8..15] order.
    const uint2 a=transpose_pair(r.a,source), c=transpose_pair(r.c,source), z=transpose_pair(r.z,source);
    uint2 lo,hi;
    if (Shared) {
        const uint2 h=transpose_pair(r.h,source);
        const uint shift=(fm&3)*8;
        lo=((fm<4 ? a : c)>>shift)&255u;
        hi=((fm<4 ? z : h)>>shift)&255u;
    } else {
        const uint shift=(fm&3)*6;
        lo=((fm<4 ? a : ((a>>24)|(c<<8)))>>shift)&63u;
        hi=((fm<4 ? ((c>>16)|(z<<16)) : (z>>8))>>shift)&63u;
    }
#endif
    return fma(float4(uint4(lo,hi)),r.scale.xyxy,r.bias.xyxy);
}

template<bool GU, bool Shared=false, uint BM32Tiles=4>
inline void ht_project(
    const device uchar* gw, const device uchar* gs, const device uchar* gb,
    const device uchar* uw, const device uchar* us, const device uchar* ub,
    const device half2* x, const device uint* sorted, device half2* dst,
    uint4 item, uint M, uint column, uint lane) {
    const uint fm=((lane>>2u)&4u)+((lane>>1u)&3u);
    const uint fn=((lane>>2u)&2u)*2u+(lane&1u)*2u;
    const uint width=GU?D:I, out=GU?I:D;
#ifdef HT_BM64
    constexpr uint tiles=8;
#else
    constexpr uint tiles=BM32Tiles;
#endif
    const uint row0=(Shared?0:item.x*out)+column;
    uint inOff[tiles],outOff[tiles];
    simdgroup_float8x8 G[tiles],U[tiles];
    #pragma unroll
    for (uint j=0;j<tiles;++j) {
        G[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        if (GU) U[j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        const uint pos=item.y+min(fm+8*j,item.z-1u);
        const uint slot=(tiles==8 && Shared)?pos:sorted[pos];
        inOff[j]=(GU ? (Shared ? slot-M*K : slot/K) : pos)*(width/2);
        outOff[j]=(GU ? pos : slot)*(out/2)+(column+fn)/2;
    }
    for (uint k=0;k<width;k+=64) {
        const QPair g=read_group<Shared>(gw,gs,gb,row0,width,k,lane,fn);
        QPair u;
        if (GU) u=read_group<Shared>(uw,us,ub,row0,width,k,lane,fn);
        #pragma unroll
        for (uint q=0;q<4;++q) {
            const float4 gv=fragments<Shared>(g,fm,fn,q);
            float4 uv;
            if (GU) uv=fragments<Shared>(u,fm,fn,q);
            #pragma unroll
            for (uint h=0;h<2;++h) {
                simdgroup_float8x8 wg,wu;
                wg.thread_elements()[0]=gv[2*h]; wg.thread_elements()[1]=gv[2*h+1];
                if (GU) {
                    wu.thread_elements()[0]=uv[2*h]; wu.thread_elements()[1]=uv[2*h+1];
                }
                #pragma unroll
                for (uint j=0;j<tiles;++j) {
                    const float2 v=float2(x[inOff[j]+(k+16*q+8*h+fn)/2]);
                    simdgroup_float8x8 a;
                    a.thread_elements()[0]=v.x; a.thread_elements()[1]=v.y;
                    simdgroup_multiply_accumulate(G[j],a,wg,G[j]);
                    if (GU) simdgroup_multiply_accumulate(U[j],a,wu,U[j]);
                }
            }
        }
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
