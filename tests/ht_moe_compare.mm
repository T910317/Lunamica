// Side-by-side synthetic MoE benchmark. No checkpoint, server or network.
// Reuse the mixed-layout generator and independent quantization checks.
#define main ht01_component_main
#include "ht_moe.mm"
#undef main

namespace {
using namespace q4m;
void compare(bool full) {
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
}
}
int main(int argc,char**) {
    @autoreleasepool {
        try { compare(argc>1); }
        catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
    }
    return 0;
}
