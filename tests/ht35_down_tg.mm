// Mixed Q6/Q8 g64 decode, M=1. Synthetic only. See ht35_down_tg.md.
#define HT_MOE_DISPATCH_TEST 1
#define main ht_moe_component_main
#include "ht_moe.mm"
#undef main
#include <array>

namespace {
using namespace q4m;
using moe_detail::Core;
using moe_detail::HtMoe;
constexpr auto flag = "LUNAMICA_HT35_DOWN_TG";
constexpr std::array<uint32_t,4> variants{0,64,128,256};

void boundaries() {
    Dims d;
    d.mixed_moe = true;
    auto parse = [&](const char* value) { return HtMoe::decode1_requested(d,value); };
    require(parse(nullptr)==0,"not opt-in");
    for (const char* s : {"", "0", "1", "32", " 64", "64 ", "064", "64x", "+128", "-128", "255", "512"})
        require(parse(s)==0, "not an exact opt-in");
    for (auto n : variants) require(parse(std::to_string(n).c_str())==n,"valid opt-in rejected");
    d.mixed_moe = false;
    require(!parse("64"),"Q4 opt-in");
    d.mixed_moe = true;
    for (auto member : {&Dims::D,&Dims::E,&Dims::I,&Dims::SI,&Dims::K}) {
        d.*member /= 2;
        require(!parse("128"),"untested dimensions accepted");
        d.*member *= 2;
    }
}

constexpr uint32_t D=2048, E=256, K=8, I=512, HC=4, max_m=9;
constexpr uint32_t groups = E/K;

MoeWeights fixture(id<MTLDevice> dev) {
    MoeWeights w;
    w.router = tensor(dev, mi::DType::BF16, {E,D});
    std::memset(ptr<void>(w.router),0,w.router.nbytes);
    for (uint32_t e=0; e<E; ++e) ptr<uint16_t>(w.router)[e*D+e] = bf(1.f);
    w.gate=quant(dev,E,I,D,1);
    w.up=quant(dev,E,I,D,2);
    w.down=quant(dev,E,D,I,3);
    w.sh_gate=quant(dev,0,I,D,4);
    w.sh_up=quant(dev,0,I,D,5);
    w.sh_down=quant(dev,0,D,I,6);
    w.sh_router.in=D;
    w.sh_router.out=1;
    w.sh_router.bits=16;
    w.sh_router.w=tensor(dev,mi::DType::BF16,{1,D});
    for (uint32_t i=0; i<D; ++i) ptr<uint16_t>(w.sh_router.w)[i]=bf((int(i%13)-6)/64.f);
    // Non-dyadic scale variation, asymmetry, and unaligned Q6 + Q8 loads.
    for (auto* q : {&w.down,&w.sh_down}) {
        for (uint32_t g=0; g<q->s.numel(); ++g) {
            float sc = fp(ptr<uint16_t>(q->s)[g])*(0.55f+sample(g,83,8)/245.f);
            ptr<uint16_t>(q->s)[g] = bf(sc);
            ptr<uint16_t>(q->b)[g] = bf(-sc*(float(1u<<(q->bits-1))-sample(g,79,8)/29.f));
        }
        for (auto* t : {&q->s,&q->b,&q->w}) {
            auto b=static_cast<uint8_t*>([(id<MTLBuffer>)t->buffer contents]);
            t->offset=t==&q->s ? 3u : 1u;
            std::memmove(b+t->offset,t->host_ptr,t->nbytes);
            t->host_ptr=b+t->offset;
        }
    }
    return w;
}

void run_down_tg() {
    auto dev=MTLCreateSystemDefaultDevice();
    auto queue=[dev newCommandQueue];
    require(dev && queue,"Metal unavailable");
    Dims d;
    d.mixed_moe=true;
    d.max_rows=max_m;
    setenv("LUNAMICA_MIXED_TILE","1",1);
    setenv("LUNAMICA_FAST_MOE","1",1);
    std::array<Core,4> cores;
    auto& base=cores[0];
    for (size_t i=0; i<cores.size(); ++i) {
        if (i) setenv(flag,std::to_string(variants[i]).c_str(),1);
        else unsetenv(flag);
        auto& c=cores[i];
        c.init(dev,d);
        require(c.native.decode1_threads==variants[i] && bool(c.native.decode1)==bool(i),"PSO opt-in mismatch");
    }
    unsetenv(flag);
    const auto w=fixture(dev);
    id<MTLBuffer> inputs[groups], indices[groups];
    for (uint32_t g=0; g<groups; ++g) {
        indices[g]=make_buf(dev, K*4);
        inputs[g]=make_buf(dev, max_m*D*2);
        auto x=static_cast<__fp16*>(inputs[g].contents);
        for (uint32_t m=0; m<max_m; ++m) {
            for (uint32_t i=0; i<D; ++i)
                x[m*D+i]=i<E ? -1.f : (int(sample(m*D+i,41+g,16))-32768)/(35139.f+73.3f*float(i%13));
            for (uint32_t k=0; k<K; ++k) {
                const auto e = ((g+m)%groups)+k*groups;
                if (!m) static_cast<uint32_t*>(indices[g].contents)[k]=e;
                x[m*D+e]=float((k*13+g)%K)/9.f;
            }
        }
    }
    auto inject=make_buf(dev,max_m*HC*4);
    for (uint32_t j=0; j<max_m*HC; ++j) static_cast<float*>(inject.contents)[j]=(int(j%7)-4)/17.f;
    auto y=make_buf(dev,max_m*D*4+128), yr=make_buf(dev,y.length);
    auto h=make_buf(dev,max_m*HC*D*4+128), hr=make_buf(dev,h.length);
    auto submit=[&](MTLDispatchType type, auto encode) {
        auto cb=[queue commandBuffer];
        auto enc=[cb computeCommandEncoderWithDispatchType:type];
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        return (cb.GPUEndTime-cb.GPUStartTime)*1e6;
    };
    auto poison=[&](id<MTLBuffer> out, id<MTLBuffer> hidden, uint32_t m) {
        std::memset(out.contents,0xff,out.length);
        std::memset(hidden.contents,0xff,hidden.length);
        std::fill_n(static_cast<float*>(hidden.contents),size_t(m)*D*HC,0.3125f);
    };
    auto equal=[](id<MTLBuffer> a,id<MTLBuffer> b,size_t size,const char* msg) {
        require(!std::memcmp(a.contents,b.contents,size),msg);
    };
    unsigned exact=0;
    for (uint32_t m : {1u,2u,8u,9u}) for (uint32_t g : {0u,13u,31u}) {
        for (bool fused : {false,true}) for (auto type : {MTLDispatchTypeSerial,MTLDispatchTypeConcurrent}) @autoreleasepool {
            if (m==9 && fused) continue;
            for (size_t j=0; j<cores.size(); ++j) {
                auto& c=cores[j];
                auto out=j ? y : yr;
                auto hidden=j ? h : hr;
                poison(out,hidden,m);
                c.observed_decode=nil;
                c.observed_decode_threads=0;
                submit(type,[&](auto enc) {
                    if (fused) require(c.encode_inject(enc,w,inputs[g],out,hidden,inject,m),"missing fused decode");
                    else c.encode(enc,w,inputs[g],out,m);
                });
                auto expected = m>8 ? nil : m==1 && j ? c.native.decode1 : c.native.decode;
                require(c.observed_decode==expected,"wrong down dispatch");
                require(c.observed_decode_threads==(m>8 ? 0 : m==1 && j ? variants[j] : 128),"wrong down group size");
                auto values=static_cast<const float*>(out.contents);
                require(std::all_of(values,values+m*D,[](float v){return std::isfinite(v);}),"invalid y");
                require(static_cast<uint32_t*>(out.contents)[m*D]==UINT32_MAX,"wrote beyond y");
                require(static_cast<uint32_t*>(hidden.contents)[m*HC*D]==UINT32_MAX,"wrote beyond HC");
                equal(c.idx,indices[g],K*4,"wrong routed experts");
                if (j) {
                    equal(c.idx,base.idx,m*K*4,"changed top-k IDs");
                    equal(c.wt,base.wt,m*K*4,"changed probabilities");
                    equal(c.sg,base.sg,m*4,"changed shared gate");
                    equal(c.mid,base.mid,m*(K+1)*I*2,"changed intermediate");
                    equal(out,yr,yr.length,"not bit-exact y");
                    equal(hidden,hr,hr.length,"not bit-exact HC");
                    ++exact;
                }
            }
        }
    }
    std::fprintf(stderr,"bit-exact comparisons=%u including M=1,2,8,9 and serial+concurrent\n",exact);
    // A missing optional pipeline must retain the original geometry.
    auto& last=cores.back();
    auto saved_decode=last.native.decode1;
    last.native.decode1=nil;
    submit(MTLDispatchTypeSerial,[&](auto enc){ base.encode(enc,w,inputs[0],yr,1); });
    submit(MTLDispatchTypeSerial,[&](auto enc){ last.encode(enc,w,inputs[0],y,1); });
    require(last.observed_decode==last.native.decode && last.observed_decode_threads==128,"bad fallback");
    equal(y,yr,D*4,"fallback mismatch");
    last.native.decode1=saved_decode;
    // Exercise the same M=1 dispatch used in production. Encode 32 calls per
    // command buffer, varying either only the expert IDs or the entire input.
    enum Mode { Hot, Rotating, MoE };
    const char* names[]={"hot_down","rotating_down","rotating_moe"};
    auto batch=[&](size_t j, Mode mode, uint32_t start) {
        auto& c=cores[j];
        auto saved=c.idx;
        auto out=j ? y : yr;
        auto hidden=j ? h : hr;
        poison(out,hidden,1);
        // Precompute a matching mid, gate and top-k. Rotating down intentionally
        // varies only idx to separate weight locality from the complete MoE.
        if (mode!=MoE)
            submit(MTLDispatchTypeSerial,[&](auto enc){ c.encode(enc,w,inputs[start],out,1); });
        const auto us=submit(MTLDispatchTypeConcurrent,[&](auto enc) {
            for (uint32_t i=0; i<groups; ++i) {
                const uint32_t g=(start+i*13)%groups;
                if (i) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (mode==MoE)
                    require(c.encode_inject(enc,w,inputs[g],out,hidden,inject,1),"missing fused decode");
                else {
                    if (mode==Rotating) c.idx=indices[g];
                    c.encode_native_decode_down(enc,w,out,1,hidden,inject);
                }
            }
        });
        c.idx=saved;
        return us/groups;
    };
    // Balanced Latin square with every immediate predecessor represented.
    constexpr unsigned order[][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    std::array<float,D> first_y;
    std::array<float,D*HC> first_h;
    unsigned pairs=0;
    std::puts("mode,round,position,tg,gpu_us_per_call");
    for (auto mode : {Hot,Rotating,MoE}) {
        for (size_t j=0; j<4; ++j) @autoreleasepool {
            batch(j,mode,0);
            if (j) {
                equal(yr,y,yr.length,"batch y differs");
                equal(hr,h,hr.length,"batch HC differs");
            }
        }
        for (unsigned r=0; r<20; ++r) for (unsigned pos=0; pos<4; ++pos) @autoreleasepool {
            auto j=order[r%4][pos];
            auto us=batch(j,mode,r*7%groups);
            require(us>0 && std::isfinite(us),"GPU timer");
            auto out=j ? y : yr;
            auto hidden=j ? h : hr;
            auto values=static_cast<const float*>(out.contents);
            auto states=static_cast<const float*>(hidden.contents);
            require(std::all_of(values,values+D,[](float v){return std::isfinite(v);}),"invalid batched y");
            require(std::all_of(states,states+D*HC,[](float v){return std::isfinite(v);}),"invalid batched HC");
            if (!pos) {
                std::memcpy(first_y.data(),values,sizeof(first_y));
                std::memcpy(first_h.data(),states,sizeof(first_h));
            } else {
                require(!std::memcmp(first_y.data(),values,sizeof(first_y)),"timed y differs");
                require(!std::memcmp(first_h.data(),states,sizeof(first_h)),"timed HC differs");
                ++pairs;
            }
            std::printf("%s,%u,%u,%u,%.6f\n",names[mode],r,pos,variants[j],us);
        }
    }
    std::fprintf(stderr,"timed bit-exact comparisons=%u\n",pairs);
    last.init(dev,d);
    require(!last.native.decode1 && !last.native.decode1_threads,"stale launch configuration after reinit");
}
}
int main() {
    @autoreleasepool {
        try { boundaries(); run_down_tg(); }
        catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
    }
    return 0;
}
