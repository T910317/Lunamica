// Side-by-side synthetic MoE benchmark. No checkpoint, server or network.
// Reuse the mixed-layout generator and independent quantization checks.
#define main ht01_component_main
#include "ht_moe.mm"
#undef main
#include <array>

namespace {
using namespace q4m;
// Compare the exact mixed BM32 path to the optional large-prefill path.
// Keep matrix generation, CPU reference checks and mapped offsets shared.
template<class Run>
void compare_fast(id<MTLDevice> dev, const Dims& d, moe_detail::Core& base,
                  id<MTLBuffer> x, id<MTLBuffer> ref, id<MTLBuffer> y, Run& once) {
    const auto E=d.E, D=d.D, K=d.K, I=d.I;
    setenv("LUNAMICA_FAST_MOE","1",1);
    setenv("LUNAMICA_FAST_GU","1",1);
    moe_detail::Core fast;
    fast.init(dev,d);
    const bool full=d.max_rows==2048;
    const auto reg = std::getenv("LUNAMICA_FAST_MOE_REG");
    require(!base.native.registers && fast.native.registers==(full && reg && !std::strcmp(reg,"1")),
            "register MoE profile");
    require(!base.native.decode_gu && bool(fast.native.decode_gu)==full, "decode GU opt-in and shape guard");
    require(!base.native.tile64_gu && !base.native.tile64_down,"BM64 opt-in only");
    require((fast.native.tile64_gu && fast.native.tile64_down)==full,"BM64 shape guard");
    constexpr std::array<uint32_t,7> tails{1,31,32,33,63,64,65};
    enum Route { balanced, skewed, ragged, scattered };
    struct Trial { uint32_t rows; Route route; bool time; };
    std::vector<Trial> cases{
        {1,balanced,full},{1,skewed,false},{2,scattered,false},{3,balanced,false},
        {4,skewed,false},{5,balanced,false},{6,scattered,false},{7,skewed,false},
        {8,balanced,full},{8,scattered,false},{9,balanced,false},{255,balanced,false},{256,balanced,full},
        {257,skewed,false},{354,scattered,full},
        {511,balanced,false},{512,balanced,full},{512,skewed,false},{512,ragged,false}
    };
    if(full) cases.insert(cases.end(),{
        {513,ragged,false},{1023,balanced,false},{1024,balanced,false},
        {1025,ragged,false},{1535,balanced,false},{1536,balanced,true},
        {1536,scattered,true},{1536,skewed,true},{1537,ragged,true},{1792,balanced,true},
        {1984,scattered,true},{2047,ragged,false},{2048,balanced,true},
        {2048,skewed,true},{2048,ragged,true},{2048,scattered,true}
    });
    const auto same=[](id<MTLBuffer> a,id<MTLBuffer> b,size_t bytes,const char* name) {
        require(bytes<=a.length && bytes<=b.length,"comparison size");
        require(!std::memcmp(a.contents,b.contents,bytes),name);
    };
    for(const auto [M,route,time]:cases) @autoreleasepool {
        auto in=static_cast<__fp16*>(x.contents);
        for(uint32_t m=0;m<M;++m) {
            uint32_t group=0, rem=m;
            if(route==ragged) while(group<tails.size() && rem>=tails[group]) {
                rem-=tails[group++];
            }
            for(uint32_t i=0;i<D;++i) {
                float v=(int(sample(m*D+i,7,8))-128)/256.f;
                if(i<E && route==balanced) v=((m*19+i*7)%E)/float(E)-0.5f;
                if(i<E && (route==skewed || route==ragged))
                    v=(i/K==group) ? 0.25f+(i%K)/64.f : -0.5f;
                in[m*D+i]=v;
            }
        }
        const size_t S=size_t(M)*(K+1);
        for(bool serial:{false,true}) {
            // BM64 sorting omits the shared expert. A poisoned, in-range
            // slot detects accidental reads of the unused sorted tail.
            std::fill_n(static_cast<uint32_t*>(fast.sorted.contents)+M*K,M,M*K);
            auto fill=[](id<MTLBuffer> b,size_t n) {
                std::memset(b.contents,0xff,std::min<size_t>(b.length,n+128));
            };
            fill(fast.mid,S*I*2);
            fill(fast.slots,S*D*2);
            fill(y,size_t(M)*D*4);
            constexpr uint32_t sentinel=0xffffffffu;
            auto nitems=static_cast<uint32_t*>(fast.nitems.contents);
            nitems[1]=sentinel;
            auto baseline=static_cast<uint32_t*>(base.nitems.contents);
            baseline[1]=sentinel;
            once(base,ref,M,serial);
            once(fast,y,M,serial);
            const bool used64=nitems[1]!=sentinel;
            require(baseline[1]==sentinel,"BM64 selected by default");
            require(used64==(full && M>=1536),"wrong mixed BM64 dispatch");
            same(base.idx,fast.idx,M*K*4,"fast expert IDs");
            same(base.wt,fast.wt,M*K*4,"fast probabilities");
            same(base.sg,fast.sg,M*4,"fast shared gate");
            same(base.mid,fast.mid,S*I*2,"fast intermediate, including shared");
            same(ref,y,size_t(M)*D*4,"fast output");
            if(M>8) {
                same(base.slots,fast.slots,S*D*2,"fast slots, including shared");
                same(base.sorted,fast.sorted,M*K*4,"fast routed permutation");
            }
            auto guard=[](id<MTLBuffer> b,size_t n) {
                const auto* p=static_cast<const uint8_t*>(b.contents);
                for(size_t j=n;j<std::min<size_t>(b.length,n+128);++j)
                    require(p[j]==0xff,"write past last row");
            };
            guard(fast.mid,S*I*2);
            guard(fast.slots,S*D*2);
            guard(y,size_t(M)*D*4);
            if(used64) {
                const auto* counts=static_cast<const uint32_t*>(fast.counts.contents);
                uint32_t large=0,small=0;
                for(uint32_t e=0;e<E;++e) {
                    const auto n=counts[e];
                    if(route==ragged && e/K<tails.size())
                        require(n==tails[e/K],"missing tail boundary");
                    if(route==skewed) require(n==(e<K ? M : 0u),"inactive expert");
                    large+=n/64+(n%64>32);
                    small+=(n%64>0 && n%64<=32);
                }
                require(large==nitems[0] && small==nitems[1],"BM64 work lists");
            }
        }
        std::printf("fast-check M=%u route=%d exact serial+concurrent\n",M,int(route));
        if(time) for(int j=0;j<8;++j) {
            double first,second;
            if(j%4==0 || j%4==3) { first=once(base,ref,M,false); second=once(fast,y,M,false); }
            else { second=once(fast,y,M,false); first=once(base,ref,M,false); }
            std::printf("fast-gpu %u %d %d %.5f %.5f\n",M,int(route),j,first,second);
        }
    }
    // Both pipelines are required. A missing PSO must fall back to BM32
    // for the entire projection, including the sort and shared expert.
    if(full) {
        fast.native.tile64_down=nil;
        once(fast,y,d.max_rows,false);
        same(ref,y,size_t(d.max_rows)*D*4,"incomplete pipeline fallback");
        Dims unsupported=d;
        unsupported.I=unsupported.SI=256;
        fast.init(dev,unsupported);
        require(!fast.native.registers && !fast.native.decode_gu && !fast.native.tile64_gu && !fast.native.tile64_down,"unmeasured shape");
    }
    setenv("LUNAMICA_FAST_GU","0",1);
    setenv("LUNAMICA_FAST_MOE","0",1);
    fast.init(dev,d);
    require(!fast.native.registers && !fast.native.decode_gu, "disabled decode GU and registers");
    require(fast.native.tile_gu && !fast.native.tile64_gu && !fast.native.tile64_down,"BM64 disabled");
    // The existing grouped kernels must remain selectable independently.
    setenv("LUNAMICA_FAST_GU","1",1);
    setenv("LUNAMICA_FAST_MOE","1",1);
    unsetenv("LUNAMICA_MIXED_TILE");
    fast.init(dev,d);
    require(!fast.native.registers && !fast.native.decode_gu && !fast.native.tile_gu && !fast.native.tile_down &&
            !fast.native.tile64_gu && !fast.native.tile64_down,"fast path requires mixed tiling");
    unsetenv("LUNAMICA_FAST_GU");
    unsetenv("LUNAMICA_FAST_MOE");
}

void compare(bool full, bool fast_only) {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    require(dev && queue, "metal");
    Dims d;
    if (!full) { d.E=64; d.D=1024; d.I=d.SI=128; d.K=4; }
    d.max_rows = full ? 2048 : 512;
    d.mixed_moe = true;
    const auto E=d.E, D=d.D, I=d.I, K=d.K;
    MoeWeights w;
    w.router=tensor(dev,mi::DType::BF16,{E,D});
    std::memset(ptr<void>(w.router),0,w.router.nbytes);
    for(uint32_t i=0;i<E;++i) ptr<uint16_t>(w.router)[i*D+i] = bf(1.f);
    w.gate=quant(dev,E,I,D,1); w.up=quant(dev,E,I,D,2); w.down=quant(dev,E,D,I,3);
    w.sh_gate=quant(dev,0,I,D,4); w.sh_up=quant(dev,0,I,D,5); w.sh_down=quant(dev,0,D,I,6);
    w.sh_router.in=D; w.sh_router.out=1; w.sh_router.bits=16;
    w.sh_router.w=tensor(dev,mi::DType::BF16,{1,D});
    for (uint32_t i=0;i<D;++i) ptr<uint16_t>(w.sh_router.w)[i]=bf((int(i%13)-6)/64.f);
    // Place both Q6 and Q8 inputs on non-word offsets like mapped shards.
    for (auto* q : {&w.gate,&w.up,&w.down,&w.sh_gate,&w.sh_up,&w.sh_down}) {
        for (auto* t : {&q->w,&q->s,&q->b}) {
            auto dst = static_cast<uint8_t*>([(id<MTLBuffer>)t->buffer contents]);
            t->offset = t == &q->s ? 3 : 1;
            std::memmove(dst + t->offset,t->host_ptr,t->nbytes);
            t->host_ptr = dst + t->offset;
        }
    }
    auto x=make_buf(dev,d.max_rows*D*2);
    auto y=make_buf(dev,d.max_rows*D*4);
    auto ref=make_buf(dev,d.max_rows*D*4);
    moe_detail::Core a,b;
    unsetenv("LUNAMICA_FAST_GU");
    unsetenv("LUNAMICA_FAST_MOE");
    unsetenv("LUNAMICA_MIXED_TILE");
    a.init(dev,d);
    setenv("LUNAMICA_MIXED_TILE","1",1);
    b.init(dev,d);
    require(!a.native.tile_gu && b.native.tile_gu && b.native.tile_down, "opt-in only");
    auto once=[&](auto& c,id<MTLBuffer> out, uint32_t M, bool serial) {
        auto cb=[queue commandBuffer];
        auto enc=[cb computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
        c.encode(enc,w,x,out,M);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        return 1000.*(cb.GPUEndTime-cb.GPUStartTime);
    };
    if(fast_only) return compare_fast(dev,d,b,x,ref,y,once);
    auto check=[&](const void* first, const void* second, size_t count, auto zero) {
        auto l=static_cast<const decltype(zero)*>(first),r=static_cast<const decltype(zero)*>(second);
        double diff=0,norm=0;
        for(size_t j=0;j<count;++j) {
            double L=l[j], R=r[j];
            require(std::isfinite(L) && std::isfinite(R), "NaN or Inf");
            diff+=(L-R)*(L-R); norm+=L*L;
        }
        require(norm>0, "empty");
        return std::sqrt(diff/norm);
    };
    std::vector<uint32_t> rows{8,9,95,96,97,127,128,129,255,256,259,512};
    if(full){rows.push_back(1025);rows.push_back(2048);}
    rows.push_back(257);
    for(auto M: rows) @autoreleasepool {
        auto p=static_cast<__fp16*>(x.contents);
        for (uint32_t m=0;m<M;++m) for(uint32_t i=0;i<D;++i) {
            uint32_t row=M==257 ? 0u : m;
            p[m*D+i] = i<E ? ((row*19+i*7)%E)/float(E)-0.5f :
                (int(sample(m*D+i,7,8))-128)/256.f;
        }
        const size_t S=M*(K+1);
        for(bool serial : {false,true}) {
            std::memset(b.mid.contents,0xff,S*I*2);
            std::memset(b.slots.contents,0xff,S*D*2);
            std::memset(y.contents,0xff,M*D*4);
            once(a,ref,M,serial);once(b,y,M,serial);
            require(!memcmp(a.idx.contents,b.idx.contents,M*K*4), "expert IDs");
            require(!memcmp(a.wt.contents,b.wt.contents,M*K*4), "expert probabilities");
            double mid=check(a.mid.contents,b.mid.contents,S*I,(__fp16)0);
            double slots=0;
            if(M>8) {
                require(!memcmp(a.sorted.contents,b.sorted.contents,S*4),"slot permutation");
                const auto n=*static_cast<const uint32_t*>(b.nitems.contents);
                const auto items=static_cast<const uint32_t*>(b.items.contents);
                require(n>0 && n<=b.max_items,"item count");
                // The shared expert sees all M rows, even with skewed routes.
                const uint32_t bm=M<256 ? 8 : 32;
                uint32_t covered=0, largest=0;
                for(uint32_t j=0;j<n;++j) {
                    const auto count=items[4*j+2];
                    require(count>=1 && count<=bm && items[4*j+1]==covered,"row coverage");
                    covered+=count;
                    if(items[4*j]==E) largest=std::max(largest,count);
                }
                require(covered==S && largest==bm,"wrong item size");
                slots=check(a.slots.contents,b.slots.contents,S*D,(__fp16)0);
            }
            double out=check(ref.contents,y.contents,M*D,0.f);
            double worst=0;
            for(uint32_t i=0;i<M;++i) {
                const auto left=static_cast<const float*>(ref.contents)+i*D;
                const auto right=static_cast<const float*>(y.contents)+i*D;
                worst=std::max(worst,check(left,right,D,0.f));
            }
            std::printf("check %u mid=%.9g slots=%.9g y=%.9g worst=%.9g serial=%d\n",M,mid,slots,out,worst,int(serial));
            require(worst<1e-3,"row error");
            require(mid<1e-3 && slots<1e-3 && out<1e-3,"difference");
            if(M<256)require(mid==0 && slots==0 && out==0,"unexpected change in short path");
        }
        if(M==128 || M==256 || M==512 || M==2048 || M==257) for(int j=0;j<4;++j) {
            double first,second;
            if(j==0 || j==3) { first=once(a,ref,M,false); second=once(b,y,M,false); }
            else { second=once(b,y,M,false); first=once(a,ref,M,false); }
            std::printf("gpu %u %d %.4f %.4f\n",M,j,first,second);
        }
    }
    compare_fast(dev,d,b,x,ref,y,once);
}
}
int main(int argc,char** argv) {
    @autoreleasepool {
        try { compare(argc>1 && !std::strcmp(argv[1],"--full"),
                      argc>1 && !std::strcmp(argv[argc-1],"--fast-only")); }
        catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
    }
    return 0;
}
