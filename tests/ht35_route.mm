// Synthetic HT35 routing. No model, Core ML or server. Run from the checkout:
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_route.mm build/libmometal_runtime.a build/libmometal_host.a -flto=thin -mmacosx-version-min=15.0 -framework Metal -framework Foundation -o build/ht35_route
// MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders" build/ht35_route
#define HT_MOE_DISPATCH_TEST 1
#define main ht_moe_component_main
#include "ht_moe.mm"
#undef main
#include "ht35_route.hpp"
#include <array>

namespace {
using namespace q4m;
void reject_invalid() {
    Moe moe;
    MoeWeights w;
    Ht35Route route;
    auto reject = [&](uint32_t M) {
        bool refused = false;
        try { Ht35Route::prepare(moe, nil, w, nil, M, route); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "uninitialized or unsupported split accepted");
    };
    for (uint32_t M : {0u, 1u, 1535u, 1536u, 2049u}) reject(M);
}

void run_split() {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    require(dev && queue, "Metal device unavailable");
    setenv("LUNAMICA_MIXED_TILE", "1", 1);
    setenv("LUNAMICA_FAST_MOE", "1", 1);
    Dims d;
    d.mixed_moe = true;
    d.max_rows = 2048;
    constexpr uint32_t M = 1537, D = 2048, I = 512, K = 8, E = 256;
    constexpr uint32_t capacity = 65, is = 96, os = 128;
    MoeWeights w;
    w.router = tensor(dev, mi::DType::BF16, {E,D});
    std::memset(ptr<void>(w.router), 0, w.router.nbytes);
    for (uint32_t e = 0; e < E; ++e) ptr<uint16_t>(w.router)[e*D+e] = bf(1.f);
    w.gate = quant(dev,E,I,D,1);
    w.up = quant(dev,E,I,D,2);
    w.down = quant(dev,E,D,I,3);
    w.sh_gate = quant(dev,0,I,D,4);
    w.sh_up = quant(dev,0,I,D,5);
    w.sh_down = quant(dev,0,D,I,6);
    w.sh_router.in = D;
    w.sh_router.out = 1;
    w.sh_router.bits = 16;
    w.sh_router.w = tensor(dev, mi::DType::BF16, {1,D});
    std::memset(ptr<void>(w.sh_router.w), 0, w.sh_router.w.nbytes);

    auto xb = make_buf(dev, size_t(M)*D*2);
    auto* x = static_cast<__fp16*>(xb.contents);
    // Non-contiguous token rows, varying k for the same expert. The first
    // five experts under test have 0, 32, 33, 65 and 66 rows respectively.
    std::array<std::vector<uint32_t>, E> expected;
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t r = m / 5;
        uint32_t e = m % 5 ? 120 : r < 32 ? 80 : r < 65 ? 81 : r < 130 ? 82 : r < 196 ? 83 : 120;
        for (uint32_t i = 0; i < D; ++i)
            x[m*D+i] = i < E ? -1.f : (int(sample(m*D+i,8,8))-128)/256.f;
        uint32_t k = (m * 3u) % K;
        for (uint32_t j = 0; j < K; ++j) {
            const uint32_t id = j < k ? 10+j : j == k ? e : 200+j;
            expected[id].push_back(m*K+j);
            x[m*D+id] = 1.f - float(j)/32.f;
        }
    }
    Moe split;
    split.init(dev,d);
    require(split.can_route_only(M), "BM64 pipeline required");
    moe_detail::Core ref;
    ref.init(dev,d);
    auto y = make_buf(dev,size_t(M)*D*4+128);
    auto y_ref = make_buf(dev,y.length);
    auto slots = (id<MTLBuffer>)split.shared_slot_buf();
    auto mid = (id<MTLBuffer>)Ht35Route::test_mid(split);
    auto input = make_buf(dev,size_t(is)*D*2);
    auto output = make_buf(dev,size_t(os)*D*2);
    auto shadow = make_buf(dev, size_t(capacity)*D*2);
    auto stats = make_buf(dev,(E+capacity+1)*4);
    auto submit = [&](auto type, auto encode) {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoderWithDispatchType:type];
        try { encode(enc); }
        catch (...) { [enc endEncoding]; throw; }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    };
    Ht35Route route{82,capacity,is,os,input,output,stats,true};
    auto reject = [&](Ht35Route r, uint32_t n = M) {
        bool refused = false;
        try { Ht35Route::prepare(split,nil,w,xb,n,r); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused,"invalid capacity, layout or storage accepted");
    };
    for (uint32_t n : {1u,1535u,2049u}) reject(route,n);
    auto bad = route;
    bad.rows = 0; reject(bad);
    bad = route; bad.expert = E; reject(bad);
    bad = route; bad.in_stride = capacity-1; reject(bad);
    bad = route; bad.out_stride = capacity-1; reject(bad);
    bad = route; bad.output = nil; reject(bad);
    bad = route; bad.stats = make_buf(dev,(E+capacity)*4-1); reject(bad);
    bad = route; bad.input = xb; reject(bad);
    bad = route; bad.output = slots; reject(bad);
    bad = route; bad.input = make_buf(dev,size_t(is)*D*2-1); reject(bad);

    submit(MTLDispatchTypeSerial,[&](auto enc){ ref.encode(enc,w,xb,y_ref,M); });
    const auto* reference = static_cast<const uint16_t*>(ref.slots.contents);
    const auto* actual = static_cast<const uint16_t*>(slots.contents);
    auto* back = static_cast<uint16_t*>(output.contents);
    auto* plane = static_cast<uint16_t*>(input.contents);
    auto* meta = static_cast<uint32_t*>(stats.contents);
    const auto* ref_y = static_cast<const float*>(y_ref.contents);
    require(std::all_of(ref_y,ref_y+M*D,[](float a){return std::isfinite(a);}),"invalid reference");
    auto compare = [&] {
        require(!std::memcmp(slots.contents,reference,size_t(M)*(K+1)*D*2),"slot restore differs");
        require(!std::memcmp(y.contents,y_ref.contents,size_t(M)*D*4),"weighted output differs");
        require(static_cast<uint32_t*>(y.contents)[M*D] == UINT32_MAX,"wrote beyond output");
    };
    auto check_mid = [&](uint32_t expert, bool skipped) {
        // Mid rows use sorted expert order, not original slot order.
        size_t base = 0;
        for (uint32_t e=0; e<expert; ++e) base += expected[e].size();
        auto* p = static_cast<const uint16_t*>(mid.contents)+base*I;
        const auto n = expected[expert].size()*I;
        if (skipped) require(std::all_of(p,p+n,[](auto a){return a==UINT16_MAX;}),"GPU still executed gate/up");
        else require(!std::memcmp(p,static_cast<const uint16_t*>(ref.mid.contents)+base*I,n*2),"incorrect gate/up");
    };
    for (uint32_t test=0; test<11; ++test) @autoreleasepool {
        const uint32_t expert = std::array{79u,80u,81u,82u,83u,82u,82u,83u,80u,80u,80u}[test];
        const bool dry_run = (test >= 5 && test <= 7) || test == 10, counts_only = test == 6;
        const auto& selected = expected[expert];
        const auto type = test%2 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
        route = {expert,counts_only ? 0u : capacity,is,os,counts_only ? nil : input,
                 dry_run ? nil : output,stats,!dry_run};
        if (dry_run && !counts_only) route.reference = shadow;
        if (test >= 8) route.min_rows = test == 8 ? 32u : 33u;
        std::memset(mid.contents,0xff,mid.length);
        std::memset(shadow.contents,0xff,shadow.length);
        std::memset(input.contents,0xff,input.length);
        std::memset(output.contents,0xff,output.length);
        std::memset(stats.contents,0xcc,stats.length);
        std::memset(slots.contents,0xff,slots.length);
        std::memset(y.contents,0xff,y.length);
        submit(type,[&](auto enc) {
            Ht35Route::prepare(split,enc,w,xb,M,route);
            Ht35Route::project(split,enc,w,xb,M,false);
            if (route.reference) Ht35Route::capture(split,enc,M,route);
        });
        for (uint32_t e=0; e<E; ++e) require(meta[e]==expected[e].size(),"incorrect count");
        require(meta[E+route.rows]==0xccccccccu,"metadata overflow");
        const bool fits = selected.size() >= route.min_rows && selected.size() <= route.rows;
        check_mid(expert,!dry_run && fits);
        for (uint32_t j=0; j<route.rows; ++j) {
            const bool valid = fits && j<selected.size();
            const uint32_t slot = valid ? selected[j] : UINT32_MAX;
            require(meta[E+j]==slot,"wrong original slot");
            for (uint32_t i=0; i<D; ++i) {
                const auto value = valid ? static_cast<uint16_t*>(xb.contents)[slot/K*D+i] : 0;
                require(plane[i*is+j]==value,"wrong gather or nonzero padding");
                if (route.reference) {
                    uint16_t expected_half = valid ? reference[slot*D+i] : selected.size()<route.min_rows ? UINT16_MAX : 0;
                    require(static_cast<uint16_t*>(shadow.contents)[j*D+i]==expected_half,"shadow output mismatch");
                }
                if (valid) back[i*os+j]=reference[slot*D+i];
            }
        }
        for (uint32_t i=0; i<D; ++i)
            require(plane[i*is+route.rows]==UINT16_MAX,"gather wrote beyond plane capacity");
        for (uint32_t slot=0; slot<M*(K+1); ++slot) {
            bool skipped = !dry_run && fits && std::binary_search(selected.begin(),selected.end(),slot);
            const auto* a = actual+slot*D;
            if (skipped) require(std::all_of(a,a+D,[](auto v){return v==UINT16_MAX;}),"GPU wrote skipped expert");
            else require(!std::memcmp(a,reference+slot*D,D*2),"unrelated slot changed or missing");
        }
        submit(type,[&](auto enc) {
            if (!dry_run) Ht35Route::scatter(split,enc,M,route);
            split.encode_reduce(enc,y,M);
        });
        compare();
        if (!dry_run && fits && !selected.empty()) {
            auto gated=route;
            auto status=make_buf(dev,12);
            gated.publish=status;
            auto* gate=static_cast<uint32_t*>(status.contents);
            std::fill_n(gate,3,0u);
            // A cancelled call cannot read the external plane or a stale GPU slot.
            submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,M,gated); });
            for (auto slot:selected)
                require(std::all_of(actual+slot*D,actual+(slot+1)*D,[](auto h){return h==0;}),"cancelled output");
            require(!gate[1] && !gate[2],"spurious scatter after cancellation");
            gate[0]=1;
            const auto save=back[0];
            back[0]=0x7e01;
            submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,M,gated); });
            require(gate[1] && gate[2] && !actual[selected.front()*D],"nonfinite output leaked");
            back[0]=save;
            gate[1]=gate[2]=0;
            submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,M,gated); });
            require(!gate[1] && gate[2],"valid prediction was not used");
            for (auto slot:selected)
                require(!std::memcmp(actual+slot*D,reference+slot*D,D*2),"guarded replay mismatch");
            for (uint32_t i=0; i<D; ++i) for (size_t j=0; j<selected.size(); ++j)
                back[i*os+j] = uint16_t(0x3100u + ((i*19+j)%1024));
            submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,M,route); });
            for (uint32_t slot=0; slot<M*(K+1); ++slot) {
                auto it = std::lower_bound(selected.begin(),selected.end(),slot);
                if (it == selected.end() || *it != slot)
                    require(!std::memcmp(actual+slot*D,reference+slot*D,D*2),"scatter corrupted an unrelated slot");
                else for (uint32_t i=0; i<D; ++i)
                    require(actual[slot*D+i]==back[i*os+(it-selected.begin())],"incorrect injected value");
            }
        }
        std::printf("HT35 expert=%u rows=%zu capacity=%u min=%u skip=%d exact\n",expert,selected.size(),route.rows,route.min_rows,route.skip);
    }

    // Multiple BM64 items, tail lists, first and last expert, and external
    // shared output in one split. Exercise the optional statistics binding.
    constexpr uint32_t wide = 1536;
    auto wide_in = make_buf(dev,size_t(wide)*D*2);
    auto wide_out = make_buf(dev,size_t(wide)*D*2);
    for (uint32_t e : {10u,120u,201u,207u}) @autoreleasepool {
        const auto& chosen = expected[e];
        require(chosen.size()>128 && chosen.size()<=wide,"bad multi-tile fixture");
        route = {e,wide,wide,wide,wide_in,wide_out,nil,true};
        std::memset(mid.contents,0xff,mid.length);
        std::memset(slots.contents,0xff,slots.length);
        for (uint32_t i=0; i<D; ++i)
            for (size_t j=0; j<chosen.size(); ++j)
                static_cast<uint16_t*>(wide_out.contents)[i*wide+j] = reference[chosen[j]*D+i];
        submit(MTLDispatchTypeConcurrent,[&](auto enc) {
            Ht35Route::prepare(split,enc,w,xb,M,route);
            Ht35Route::project(split,enc,w,xb,M,true);
            Ht35Route::scatter(split,enc,M,route);
        });
        check_mid(e,true);
        require(std::all_of(actual+size_t(M)*K*D,actual+size_t(M)*(K+1)*D,
                            [](auto v){return v==UINT16_MAX;}),"external shared slot overwritten");
        auto offset = split.shared_slot_offset(M);
        std::memcpy(static_cast<uint8_t*>(slots.contents)+offset,reference+offset/2,size_t(M)*D*2);
        submit(MTLDispatchTypeConcurrent,[&](auto enc){ split.encode_reduce(enc,y,M); });
        compare();
        std::printf("HT35 expert=%u rows=%zu external shared exact\n",e,chosen.size());
    }
}
}
int main() {
    @autoreleasepool {
        try { reject_invalid(); run_split(); }
        catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
    }
    return 0;
}
