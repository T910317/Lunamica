// Synthetic HT35 routing. No model, prediction or server. Run from the checkout:
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_route.mm build/libmometal_runtime.a build/libmometal_host.a -flto=thin -mmacosx-version-min=15.0 -framework Metal -framework Foundation -o build/ht35_route
// MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders" build/ht35_route
// Optional real 512-row IOSurface buffers. Add -DHT35_IOSURFACE_TEST=1
// -framework CoreML -framework CoreVideo -framework IOSurface to the command above.
#ifdef HT35_IOSURFACE_TEST
#import <CoreML/CoreML.h>
#include "ane/ane_runtime.hpp"
#endif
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

    // A partially configured block set must fail before any encoder command.
    constexpr uint32_t B=512;
#ifdef HT35_IOSURFACE_TEST
    struct Planes {
        mi::AneIoPlane p[8];
        ~Planes() { for (auto& plane : p) mi::destroy_ane_io_plane(plane); }
    } planes;
    for (auto& plane : planes.p) {
        plane=mi::create_ane_io_plane(dev,B,D,true,false,true);
        auto array=(MLMultiArray*)plane.multi_array;
        require(mi::same_backing_iosurface(array.pixelBuffer,plane.pixel_buffer),"wrong IOSurface backing");
    }
    const uint32_t in_stride=planes.p[0].bytes_per_row/2, out_stride=planes.p[4].bytes_per_row/2;
#else
    constexpr uint32_t in_stride=544, out_stride=576;
#endif
    id<MTLBuffer> bins[4], bouts[4];
    for (unsigned b=0; b<4; ++b) {
#ifdef HT35_IOSURFACE_TEST
        require(planes.p[b].bytes_per_row==in_stride*2 && planes.p[4+b].bytes_per_row==out_stride*2,
                "inconsistent plane stride");
        bins[b]=planes.p[b].mtl_buffer;
        bouts[b]=planes.p[4+b].mtl_buffer;
#else
        bins[b]=make_buf(dev,size_t(in_stride)*D*2);
        bouts[b]=make_buf(dev,size_t(out_stride)*D*2);
#endif
    }
    auto all_stats=make_buf(dev,(E+4*B+5)*4);
    auto publication=make_buf(dev,12);
    auto all_ref=make_buf(dev,size_t(4*B)*D*2);
    Ht35Route blocks{82,4*B,in_stride,out_stride,bins[0],bouts[0],all_stats,true};
    blocks.block_rows=B;
    blocks.publish=publication;
    blocks.item_stats=true;
    for (unsigned b=1; b<4; ++b) {
        blocks.extra_input[b-1]=bins[b];
        blocks.extra_output[b-1]=bouts[b];
    }
    bad=blocks; bad.rows=0; reject(bad);
    bad=blocks; bad.rows=3*B+1; reject(bad);
    bad=blocks; bad.block_rows=256; reject(bad);
    bad=blocks; bad.rows=5*B; reject(bad);
    bad=blocks; bad.publish=nil; reject(bad);
    bad=blocks; bad.stats=nil; reject(bad);
    bad=blocks; bad.stats=make_buf(dev,(E+4*B+4)*4-1); reject(bad);
    bad=blocks; bad.extra_input[0]=nil; reject(bad);
    bad=blocks; bad.extra_output[2]=nil; reject(bad);
    bad=blocks; bad.extra_input[1]=bins[0]; reject(bad);
    bad=blocks; bad.extra_output[0]=bouts[2]; reject(bad);
    bad=blocks; bad.extra_output[0]=bins[2]; reject(bad);
    bad=blocks; bad.extra_output[2]=xb; reject(bad);
    bad=blocks; bad.extra_output[1]=make_buf(dev,size_t(out_stride)*D*2-1); reject(bad);
    bad=blocks; bad.extra_input[2]=make_buf(dev,size_t(in_stride)*D*2-1); reject(bad);

    auto weights=make_buf(dev,(4*B+1)*sizeof(float));
    auto norms=make_buf(dev,(d.max_rows+1)*sizeof(float));
    auto weighted=blocks;
    weighted.skip=false;
    weighted.publish=nil;
    weighted.reference=all_ref;
    weighted.weights=weights;
    weighted.norm=norms;
    bad=weighted; bad.norm=nil; reject(bad);
    bad=weighted; bad.weights=nil; reject(bad);
    bad=weighted; bad.reference=nil; reject(bad);
    bad=weighted; bad.norm=weights; reject(bad);
    bad=weighted; bad.weights=all_ref; reject(bad);
    bad=weighted; bad.weights=make_buf(dev,4*B*sizeof(float)-1); reject(bad);
    bad=weighted; bad.norm=make_buf(dev,M*sizeof(float)-1); reject(bad);
    bad=blocks; bad.weights=weights; bad.norm=norms; reject(bad);
    auto* captured=static_cast<float*>(weights.contents);
    auto* norm=static_cast<float*>(norms.contents);
    const auto* ref_weights=static_cast<const float*>(ref.wt.contents);
    auto clear_metrics=[&]() {
        std::memset(weights.contents,0xff,weights.length);
        std::memset(norms.contents,0xff,norms.length);
    };
    auto check_weight=[&](uint32_t j,uint32_t slot) {
        const float expected_weight=slot==UINT32_MAX ? 0.f : ref_weights[slot];
        require(captured[j]==expected_weight,"weight differs from original top-k slot");
    };
    double max_relative=0;
    auto check_norm=[&](id<MTLBuffer> buffer,uint32_t rows,bool integer) {
        const auto* values=static_cast<const float*>(buffer.contents);
        for (uint32_t m=0; m<rows; ++m) {
            double sum=0;
            for (uint32_t i=0; i<D; ++i) {
                const double value=values[m*D+i];
                sum+=value*value;
            }
            const double error=std::abs(norm[m]-sum);
            require(std::isfinite(norm[m]) && error<=(integer ? 0. : 2e-6*sum),"incorrect row norm");
            if (sum>0) max_relative=std::max(max_relative,error/sum);
        }
        require(static_cast<uint32_t*>(norms.contents)[rows]==UINT32_MAX,"norm overflow");
    };
    auto reduce_and_measure=[&](auto enc,id<MTLBuffer> out,uint32_t rows) {
        split.encode_reduce(enc,out,rows);
        if (!route.norm) return;
        if (enc.dispatchType==MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        Ht35Route::reference_norm(split,enc,out,rows,route);
    };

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
        if (test==5 || test==10) {
            route.weights=weights;
            route.norm=norms;
            clear_metrics();
        }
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
            if (route.weights) {
                check_weight(j,slot);
                if (valid) {
                    double sum=0;
                    for (unsigned k=0; k<K; ++k) sum+=std::exp(-double(k)/32.);
                    require(std::abs(captured[j]-std::exp(-double(slot%K)/32.)/sum)<2e-6,
                            "weight differs from independent softmax");
                }
            }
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
            reduce_and_measure(enc,y,M);
        });
        if (route.weights) {
            require(static_cast<uint32_t*>(weights.contents)[route.rows]==UINT32_MAX,"weight overflow");
            check_norm(y_ref,M,false);
        }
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

    // A fixed 2,048-token fixture gives independently known routing for
    // block boundaries and the hot 1,400..1,950-row experts. Distribute
    // chosen rows over the full span, filling the rest of the eight slots
    // with lower/higher IDs so k changes across tokens.
    constexpr uint32_t T=2048;
    constexpr std::array<uint32_t,12> sizes{0,511,512,513,1023,1024,1025,1400,1536,1537,1950,2048};
    auto bx=make_buf(dev,size_t(T)*D*2);
    auto by=make_buf(dev,size_t(T)*D*4);
    auto baseline=make_buf(dev,by.length);
    auto* vals=static_cast<__fp16*>(bx.contents);
    for (uint32_t j=0; j<T*D; ++j) vals[j]=j%D<E ? -1.f : (int(sample(j,7,8))-128)/256.f;
    uint32_t next=0;
    for (uint32_t i=0; i<sizes.size(); ++i) {
        for (uint32_t j=0; j<sizes[i]; ++j) {
            auto token=((next++)*37+63)%T;
            vals[token*D+80+i]=0.5f+float(i)/64.f;
        }
    }
    for (auto& bucket : expected) bucket.clear();
    for (uint32_t token=0; token<T; ++token) {
        auto* row=vals+token*D;
        auto used=std::count_if(row,row+E,[](auto h){return h>0;});
        require(used<=K,"bad fixture");
        for (uint32_t k=0; k<K-used; ++k) row[(token+k)%2 ? k : 200+k]=0.25f+float(k)/64.f;
        uint32_t rank=0;
        for (uint32_t e=0; e<E; ++e) if (row[e]>0) expected[e].push_back(token*K+rank++);
        require(rank==K,"incorrect top-k fixture");
    }
    submit(MTLDispatchTypeSerial,[&](auto enc){ ref.encode(enc,w,bx,baseline,T); });
    const auto* counts=static_cast<const uint32_t*>(ref.nitems.contents);
    auto* state=static_cast<uint32_t*>(publication.contents);
    auto* hist=static_cast<uint32_t*>(all_stats.contents);
    auto* truth=static_cast<uint16_t*>(all_ref.contents);
    struct Case { uint32_t n, blocks, minimum=1; bool capture=false; };
    constexpr Case cases[]={
        {0,4},{511,1},{512,1},{513,1},{513,2},{513,2,513},{513,2,514},
        {1023,2},{1024,2},{1025,2},{1025,3},{1400,3},{1536,3},{1537,3},{1537,4},
        {1950,4},{2048,4},{1950,4,1,true},{513,4,1,true},{1537,3,1,true},
        {513,4},{512,4},{1950,3},{1950,4,1951},{2048,4,2048}
    };
    unsigned index=0;
    for (const auto test : cases) @autoreleasepool {
        const auto n=test.n;
        const uint32_t e=80+uint32_t(std::find(sizes.begin(),sizes.end(),n)-sizes.begin());
        const auto& chosen=expected[e];
        require(chosen.size()==n,"bad expert count");
        const auto type=index++%2 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
        route=blocks;
        route.rows=test.blocks*B;
        route.min_rows=test.minimum;
        route.expert=e;
        if (test.capture) {
            route.skip=false; route.publish=nil; route.reference=all_ref;
            route.weights=weights; route.norm=norms;
            clear_metrics();
        }
        const bool fits=n>=test.minimum && n<=route.rows;
        const bool skipped=fits && route.skip;
        std::memset(mid.contents,0xff,mid.length);
        std::memset(slots.contents,0xff,slots.length);
        std::memset(all_stats.contents,0xcc,all_stats.length);
        std::memset(all_ref.contents,0xff,all_ref.length);
        std::fill_n(state,3,0u);
        for (unsigned b=0; b<4; ++b) {
            std::memset(bins[b].contents,0xff,bins[b].length);
            std::memset(bouts[b].contents,0xff,bouts[b].length);
        }
        submit(type,[&](auto enc) {
            Ht35Route::prepare(split,enc,w,bx,T,route);
            Ht35Route::project(split,enc,w,bx,T,false);
            if (test.capture) Ht35Route::capture(split,enc,T,route);
        });
        check_mid(e,skipped);
        for (uint32_t k=0; k<E; ++k) require(hist[k]==expected[k].size(),"lost top-k count");
        auto* items=hist+E+route.rows;
        uint32_t large=skipped ? n/64+uint32_t(n%64>32) : 0;
        uint32_t small=skipped && n%64>0 && n%64<=32;
        require(items[0]==large && items[1]==small,"removed GPU work items");
        require(items[2]+large==counts[0] && items[3]+small==counts[1],"retained GPU work items");
        require(items[4]==0xccccccccu,"metadata overflow");
        for (uint32_t j=0; j<route.rows; ++j) {
            const bool valid=fits && j<n;
            const uint32_t slot=valid ? chosen[j] : UINT32_MAX;
            require(hist[E+j]==slot,"bad cross-plane coordinate");
            if (test.capture) check_weight(j,slot);
            auto* src=static_cast<uint16_t*>(bins[j/B].contents);
            auto* dst=static_cast<uint16_t*>(bouts[j/B].contents);
            for (uint32_t i=0; i<D; ++i) {
                require(src[i*in_stride+j%B]==(valid ? static_cast<uint16_t*>(bx.contents)[slot/K*D+i] : 0),
                        "bad block gather or padding");
                if (test.capture) require(truth[j*D+i]==(valid ? reference[slot*D+i] : 0),"bad contiguous capture");
                if (skipped && valid) dst[i*out_stride+j%B]=reference[slot*D+i];
            }
        }
        for (unsigned b=test.blocks; b<4; ++b)
            require(static_cast<uint16_t*>(bins[b].contents)[0]==UINT16_MAX,"unused plane overwritten");
        if (in_stride>B) for (unsigned b=0; b<test.blocks; ++b)
            for (unsigned i=0; i<D; ++i)
                require(static_cast<uint16_t*>(bins[b].contents)[i*in_stride+B]==UINT16_MAX,
                        "gather wrote into channel padding");
        if (route.skip) {
            state[0]=skipped;
            submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,T,route); });
            const auto blocks_written=skipped ? (n+B-1)/B : 0u;
            require(!state[1] && (state[2]&65535u)==(skipped ? n : 0u) &&
                    (state[2]>>16)==((1u<<blocks_written)-1u),"missing row or partial block publication");
        }
        submit(type,[&](auto enc){ reduce_and_measure(enc,by,T); });
        if (test.capture) {
            require(static_cast<uint32_t*>(weights.contents)[route.rows]==UINT32_MAX,"block weight overflow");
            check_norm(baseline,T,false);
        }
        require(!std::memcmp(actual,reference,size_t(T)*(K+1)*D*2),"multi-block slot restore");
        require(!std::memcmp(by.contents,baseline.contents,by.length),"multi-block reduction");
        if (skipped && n==1950) {
            auto* last=static_cast<uint16_t*>(bouts[3].contents);
            const uint32_t off=(D-1)*out_stride+(n-1)%B;
            auto old=last[off];
            for (uint16_t bad_half : {0x7e01u,0xfc00u}) {
                state[1]=state[2]=0;
                last[off]=bad_half;
                submit(type,[&](auto enc){ Ht35Route::scatter(split,enc,T,route); });
                require(state[1] && state[2]==((15u<<16)|n) && actual[chosen.back()*D+D-1]==0,"bad half in final block");
            }
            last[off]=old;
            for (auto& plane : bouts) std::memset(plane.contents,0xff,plane.length);
            // Queue a scatter before the cancellation signal. Only 1 is
            // a valid published generation. A malformed gate fails closed.
            for (uint32_t gate : {0u, UINT32_MAX}) {
                auto done=[dev newSharedEvent];
                auto cb=[queue commandBuffer];
                require(done && cb,"event allocation");
                [cb encodeWaitForEvent:done value:1];
                auto enc=[cb computeCommandEncoderWithDispatchType:type];
                Ht35Route::scatter(split,enc,T,route);
                [enc endEncoding];
                [cb commit];
                state[0]=gate;
                state[1]=state[2]=0;
                done.signaledValue=1;
                [cb waitUntilCompleted];
                require(!cb.error && !state[1] && !state[2],"retired lane read an invalid plane");
            }
            for (uint32_t s=0; s<T*(K+1); ++s) {
                if (std::binary_search(chosen.begin(),chosen.end(),s))
                    require(std::all_of(actual+s*D,actual+(s+1)*D,[](auto h){return !h;}),"retired slot not cleared");
                else require(!std::memcmp(actual+s*D,reference+s*D,D*2),"cancellation changed another expert");
            }
        }
        std::printf("HT35 n=%u blocks=%u min=%u capture=%u removed=%u/%u kept=%u/%u exact\n",
                    n,test.blocks,test.minimum,unsigned(test.capture),items[0],items[1],items[2],items[3]);
    }

    // Exact CPU oracle for integer-valued inputs, including an all-zero
    // token and the very last channel. Keep row totals below 2^24.
    auto* known=static_cast<float*>(y.contents);
    for (uint32_t m=0; m<M; ++m)
        for (uint32_t i=0; i<D; ++i)
            known[m*D+i]=m ? float(int((m*47+i*367)%13)-6) : 0.f;
    known[M*D-1]=-31.f;
    for (auto type : {MTLDispatchTypeSerial,MTLDispatchTypeConcurrent}) {
        clear_metrics();
        submit(type,[&](auto enc){Ht35Route::reference_norm(split,enc,y,M,weighted);});
        check_norm(y,M,true);
    }
    auto reject_norm=[&](id out,Ht35Route r) {
        bool refused=false;
        try { Ht35Route::reference_norm(split,nil,out,M,r); }
        catch (const std::runtime_error&) { refused=true; }
        require(refused,"invalid norm source or mode accepted");
    };
    reject_norm(nil,weighted);
    reject_norm(make_buf(dev,size_t(M)*D*4-1),weighted);
    reject_norm(y,blocks);
    bad=weighted; bad.norm=y; reject_norm(y,bad);
    std::printf("HT35 shadow weights exact, integer norms exact, max relative norm error %.8g\n",max_relative);
}
}
int main() {
    @autoreleasepool {
        try { reject_invalid(); run_split(); }
        catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
    }
    return 0;
}
