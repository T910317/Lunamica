// Mini/Max synthetic test, no checkpoint. Build and run from the checkout:
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_tail.mm src/core/{safetensors,metal_ctx}.mm -framework Foundation -framework Metal -o build/ht35_tail
// MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders" build/ht35_tail
#define HT_MOE_DISPATCH_TEST 1
#define main ht_moe_component_main
#include "ht_moe.mm"
#undef main
#include <array>
#include <numeric>

namespace {
using namespace q4m;
using moe_detail::Core;
using moe_detail::HtMoe;
constexpr auto flag = "LUNAMICA_HT35_TAIL";
constexpr uint32_t D=2048, E=256, K=8, I=512;
using Counts = std::array<uint32_t,E>;

MoeWeights tail_fixture(id<MTLDevice> dev) {
    MoeWeights w;
    w.router=tensor(dev,mi::DType::BF16,{E,D});
    std::memset(ptr<void>(w.router),0,w.router.nbytes);
    for (uint32_t e=0;e<E;++e) ptr<uint16_t>(w.router)[e*D+e]=bf(1.f);
    w.gate=quant(dev,E,I,D,1); w.up=quant(dev,E,I,D,2); w.down=quant(dev,E,D,I,3);
    w.sh_gate=quant(dev,0,I,D,4); w.sh_up=quant(dev,0,I,D,5); w.sh_down=quant(dev,0,D,I,6);
    w.sh_router.in=D; w.sh_router.out=1; w.sh_router.bits=16;
    w.sh_router.w=tensor(dev,mi::DType::BF16,{1,D});
    for (uint32_t i=0;i<D;++i) ptr<uint16_t>(w.sh_router.w)[i]=bf((int(i%13)-6)/64.f);
    // Exercise unaligned reads, nonuniform scales and nontrivial BF16 mantissas.
    for (auto* q : {&w.gate,&w.up,&w.down,&w.sh_gate,&w.sh_up,&w.sh_down}) {
        for (uint32_t g=0;g<q->s.numel();++g) {
            const float sc=fp(ptr<uint16_t>(q->s)[g])*(0.55f+sample(g,83,8)/245.f);
            ptr<uint16_t>(q->s)[g]=bf(sc);
            ptr<uint16_t>(q->b)[g]=bf(-sc*(float(1u<<(q->bits-1))-sample(g,79,8)/29.f));
        }
        for (auto* t : {&q->w,&q->s,&q->b}) {
            auto b=static_cast<uint8_t*>([(id<MTLBuffer>)t->buffer contents]);
            t->offset=t==&q->s ? 3u : 1u;
            std::memmove(b+t->offset,t->host_ptr,t->nbytes);
            t->host_ptr=b+t->offset;
        }
    }
    return w;
}

enum Distribution { Boundaries, Skew, Spread, Uniform, Short };
Counts distribution(unsigned M, Distribution kind) {
    Counts n{};
    if (kind==Uniform) n.fill(64);
    if (kind==Skew) {
        // 79/256 experts get 1..8 rows; other experts include multiple BM64 blocks and tails.
        constexpr unsigned rest[]={9,16,17,24,25,32,33,63,64,65,72,80,88,96,97,128,136,144,152,160,161,192,200,192};
        for (unsigned e=0;e<E-1;++e) n[e]=e<79 ? 1+e%8 : rest[(e-79)%std::size(rest)];
        n.back()=M*K-std::accumulate(n.begin(),n.end(),0u);
    }
    if (kind==Spread) {
        // Same small-bucket fraction, with independent irregular larger buckets.
        // Assign the remaining rows by a deterministic positive weight per expert.
        uint32_t units=0;
        for (unsigned e=0;e<E;++e) {
            n[e]=e<79 ? 1+sample(e,53,3) : 9;
            if (e>=79) {
                const unsigned v=1+sample(e,37,8);
                units+=v*v;
            }
        }
        const unsigned remaining=M*K-std::accumulate(n.begin(),n.end(),0u);
        uint64_t cumulative=0;
        for (unsigned e=79;e<E;++e) {
            const unsigned v=1+sample(e,37,8);
            const uint64_t next=cumulative+v*v;
            n[e]+=unsigned(next*remaining/units-cumulative*remaining/units);
            cumulative=next;
        }
    }
    if (kind==Short) {
        for (unsigned e=0;e<E;++e) n[e]=e%32==31 ? 16 : e%32+1;
    }
    if (kind==Boundaries) {
        // Every routed tail size 1..32, one 33-row and one 64-row bucket, and an empty bucket.
        for (unsigned e=0;e<33;++e) n[e]=e+1;
        n[33]=64;
        for (unsigned i=625;i<M*K;++i) ++n[34+(i-625)%(E-35)];
    }
    require(std::accumulate(n.begin(),n.end(),0u)==M*K && *std::max_element(n.begin(),n.end())<=M,
            "invalid route counts");
    return n;
}

void fill_input(id<MTLBuffer> input, unsigned M, const Counts& n) {
    auto x=static_cast<__fp16*>(input.contents);
    for (unsigned m=0;m<M;++m) for (unsigned i=0;i<D;++i)
        x[m*D+i]=i<E ? -1.f : (int(sample(m*D+i,41,16))-32768)/(35139.f+73.3f*float(i%13));
    // Traverse a permutation of M token indices K times. No expert can recur within a token.
    std::vector<unsigned> order(M);
    std::iota(order.begin(),order.end(),0u);
    for (unsigned i=M-1;i>0;--i) std::swap(order[i],order[sample(i,13,16)%(i+1)]);
    unsigned cursor=0;
    for (unsigned e=0;e<E;++e) for (unsigned j=0;j<n[e];++j)
        x[D*order[cursor++%M]+e]=0.25f+float((e*37)%E)/512.f;
}

void check_counts(Core& c, const Counts& expected, unsigned M, const char* label) {
    require(!std::memcmp(c.counts.contents,expected.data(),E*4),"incorrect expert counts");
    if (M<256) return;
    const bool bm64=M>=HtMoe::min_tile64_rows;
    const auto nit=static_cast<const uint32_t*>(c.nitems.contents);
    const auto items=static_cast<const uint32_t*>(c.items.contents)+(bm64 ? c.small_items*4 : 0);
    std::array<unsigned,4> groups{}, want{};
    for (const auto n:expected) {
        if (!bm64) want[3]+=n/32;
        unsigned rem=n%(bm64?64:32);
        if (rem && rem<=32) ++want[(rem-1)/8];
    }
    for (unsigned j=0;j<nit[bm64 ? 1 : 0];++j) {
        const unsigned e=items[j*4], z=items[j*4+2];
        require(e<=E && z && z<=32,"invalid BM32 item");
        if (e<E) ++groups[(z-1)/8];
    }
    require(groups==want,"wrong BM32 tail count");
    std::fprintf(stderr,"%s M=%u routed BM32 items 1..8=%u 9..16=%u 17..24=%u 25..32=%u\n",
                 label,M,groups[0],groups[1],groups[2],groups[3]);
}

void run_tail() {
    auto dev=MTLCreateSystemDefaultDevice();
    auto queue=[dev newCommandQueue];
    require(dev && queue,"Metal unavailable");
    Dims d;
    d.max_rows=2048;
    d.mixed_moe=true;
    setenv("LUNAMICA_MIXED_TILE","1",1);
    setenv("LUNAMICA_FAST_MOE","1",1);
    unsetenv("LUNAMICA_HT35_DOWN_TG");
    unsetenv(flag);
    Core base,tail;
    base.init(dev,d);
    require(!base.native.tail_enabled,"tail enabled by default");
    for (auto s:{"", "0", "01", "true", "1 ", "2"}) require(!HtMoe::tail_requested(d,s),"invalid flag");
    Dims unsupported=d;
    unsupported.K=4;
    require(!HtMoe::tail_requested(unsupported,"1"),"unsupported shape");
    setenv(flag,"1",1);
    tail.init(dev,d);
    unsetenv(flag);
    require(tail.native.tail_enabled && tail.native.tile_gu!=base.native.tile_gu &&
            tail.native.tile_down!=base.native.tile_down,"tail pipeline inactive");
    require(base.can_route_only(2048) && tail.can_route_only(2048) &&
            tail.native.tile64_gu==base.native.tile64_gu && tail.native.tile64_down==base.native.tile64_down,
            "BM64 pipelines changed");
    const auto w=tail_fixture(dev);
    auto x=make_buf(dev,d.max_rows*D*2), y=make_buf(dev,d.max_rows*D*4+128), ref=make_buf(dev,y.length);
    auto once=[&](Core& c, id<MTLBuffer> out, unsigned M, MTLDispatchType type) {
        auto cb=[queue commandBuffer];
        auto enc=[cb computeCommandEncoderWithDispatchType:type];
        c.encode(enc,w,x,out,M);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        const double ms=(cb.GPUEndTime-cb.GPUStartTime)*1e3;
        require(std::isfinite(ms) && ms>0,"invalid GPU timer");
        return ms;
    };
    auto equal=[](id<MTLBuffer> a,id<MTLBuffer> b,size_t length,const char* label) {
        require(length<=a.length && length<=b.length && !std::memcmp(a.contents,b.contents,length),label);
    };
    struct Trial { const char* name; unsigned rows; Distribution kind; unsigned rounds; };
    const Trial trials[]={{"untiled",255,Boundaries,0},{"bm32",256,Boundaries,0},
        {"bm32_edge",1535,Boundaries,0},{"bm64_edge",1536,Boundaries,0},
        {"bm64_tails",2048,Boundaries,0},{"skew",2048,Skew,20},
        {"spread",2048,Spread,20},{"uniform",2048,Uniform,12},{"short",512,Short,12}};
    std::puts("case,rows,round,first,base_ms,tail_ms,improvement_pct");
    for (const auto& [name,M,kind,rounds]:trials) @autoreleasepool {
        const auto n=distribution(M,kind);
        fill_input(x,M,n);
        const size_t slots=size_t(M)*(K+1);
        for (auto type:{MTLDispatchTypeSerial,MTLDispatchTypeConcurrent}) {
            std::memset(y.contents,0xff,y.length);
            std::memset(tail.mid.contents,0xff,tail.mid.length);
            std::memset(tail.slots.contents,0xff,tail.slots.length);
            once(base,ref,M,type);
            once(tail,y,M,type);
            require(tail.observed_gu==(M<256?tail.native.gu:M<1536?tail.native.tile_gu:tail.native.tile64_gu),
                    "wrong prefill path");
            equal(base.idx,tail.idx,M*K*4,"routed IDs differ");
            equal(base.wt,tail.wt,M*K*4,"router weights differ");
            equal(base.sg,tail.sg,M*4,"shared gate differs");
            equal(base.sorted,tail.sorted,M*K*4,"sorted slots differ");
            equal(base.mid,tail.mid,slots*I*2,"intermediates differ");
            equal(base.slots,tail.slots,slots*D*2,"raw slots differ");
            equal(ref,y,M*D*4,"weighted output differs");
            const auto values=static_cast<const float*>(y.contents);
            require(std::all_of(values,values+M*D,[](float v){return std::isfinite(v);}),"nonfinite y");
            require(static_cast<uint32_t*>(y.contents)[M*D]==UINT32_MAX,"write past y");
            if (M<d.max_rows) {
                require(static_cast<uint16_t*>(tail.slots.contents)[slots*D]==UINT16_MAX,"write past slots");
                require(static_cast<uint16_t*>(tail.mid.contents)[slots*I]==UINT16_MAX,"write past mid");
            }
        }
        check_counts(tail,n,M,name);
        for (unsigned round=0;round<rounds;++round) @autoreleasepool {
            double a=0,b=0;
            for (unsigned i=0;i<2;++i) {
                if ((round+i)%2) b=once(tail,y,M,MTLDispatchTypeConcurrent);
                else a=once(base,ref,M,MTLDispatchTypeConcurrent);
            }
            equal(ref,y,M*D*4,"timed y differs");
            std::printf("%s,%u,%u,%c,%.6f,%.6f,%.6f\n",name,M,round,round%2?'B':'A',a,b,100*(1-b/a));
        }
    }
    tail.init(dev,d);
    require(!tail.native.tail_enabled,"stale tail pipeline after reinit");
    setenv(flag,"1",1);
    unsetenv("LUNAMICA_MIXED_TILE");
    tail.init(dev,d);
    require(!tail.native.tail_enabled && !tail.native.tile_gu && !tail.native.tile_down,"missing tile dependency");
    unsetenv(flag);
    std::fprintf(stderr,"PASS exact raw mid, slot and MoE outputs on serial and concurrent encoders\n");
}
} // namespace

int main() {
    @autoreleasepool {
        try { run_tail(); }
        catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
    }
    return 0;
}
