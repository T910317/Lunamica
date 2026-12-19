#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include "ht35_bridge.hpp"
#include "ht35_policy.hpp"
#include "ht35_route.hpp"
#include "ane_runtime.hpp"
#include "ane_builder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <stdexcept>

namespace q4m {
namespace {
constexpr unsigned Channels=2048, Experts=256, Slots=3;
using Clock = std::chrono::steady_clock;
void require35(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("HT35: ") + message);
}
struct Lane {
    Ht35Route route;
    mi::AneIoPlane in, out;
    MLModel* model=nil;
    id<MLFeatureProvider> features=nil;
    MLPredictionOptions* options=nil;
    id<MTLSharedEvent> ready=nil, done=nil;
    uint64_t ticket=0;
    uint32_t tokens=0;
    std::mutex signals, publication;
    bool pending=false;
    std::atomic<bool> terminal{false};
    std::atomic<int> outcome{0};
    std::atomic<uint64_t> nanos{0};

    ~Lane() {
        mi::destroy_ane_io_plane(in);
        mi::destroy_ane_io_plane(out);
    }
    const uint32_t* counts() const {
        return static_cast<const uint32_t*>([(id<MTLBuffer>)route.stats contents]);
    }
    bool predict() {
        NSError* err=nil;
        id<MLFeatureProvider> answer=[model predictionFromFeatures:features options:options error:&err];
        return answer && !err && mi::same_backing_iosurface(
            [answer featureValueForName:@"y"].multiArrayValue.pixelBuffer, out.pixel_buffer);
    }
    void allocate(id<MTLDevice> dev, const Ht35Plan& p, unsigned layer, MLModel* pack) {
        route.stats=[dev newBufferWithLength:sizeof(uint32_t)*(Experts+(p.census ? 0 : p.rows))
                                    options:MTLResourceStorageModeShared];
        require35(route.stats != nil, "missing route statistics buffer");
        if (p.census) return;
        model=pack;
        route.expert=static_cast<unsigned>(p.expert[layer]);
        route.rows=p.rows;
        route.min_rows=p.min_rows;
        route.skip=p.split;
        in=mi::create_ane_io_plane(dev, int(p.rows), Channels, true, false, true);
        out=mi::create_ane_io_plane(dev, int(p.rows), Channels, true, false, true);
        route.in_stride=uint32_t(in.bytes_per_row/2);
        route.out_stride=uint32_t(out.bytes_per_row/2);
        route.input=in.mtl_buffer; route.output=out.mtl_buffer;
        if (p.split) {
            route.publish=[dev newBufferWithLength:3*sizeof(uint32_t) options:MTLResourceStorageModeShared];
            require35(route.publish!=nil,"missing completion buffer");
        }
        if (!p.split) {
            route.reference=[dev newBufferWithLength:size_t(Channels)*p.rows*2 options:MTLResourceStorageModeShared];
            require35(route.reference!=nil, "no shadow buffer");
        }
        ready=[dev newSharedEvent]; done=[dev newSharedEvent];
        NSError* error=nil;
        MLFeatureValue* x=[MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)in.multi_array];
        features=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&error];
        options=[MLPredictionOptions new];
        options.outputBackings=@{@"y":(MLMultiArray*)out.multi_array};
        require35(ready && done && features && options && model && !error, "cannot prepare expert");
        require35(predict(),"warm-up failed or output backing changed");
    }
    // CPU publishes exactly once per generation. On expiry the GPU can clear
    // the skipped slots without accessing an in-flight Core ML output surface.
    uint32_t* status() const {return static_cast<uint32_t*>([(id<MTLBuffer>)route.publish contents]);}
    uint64_t arm() {
        std::lock_guard<std::mutex> lock(publication);
        require35(!pending && !terminal.load(),"retired lane");
        pending=true;
        if (route.publish) std::fill_n(status(),3,0u);
        outcome.store(0); nanos.store(0);
        return ++ticket;
    }
    // 1 = full GPU for an empty, small or overflowing bucket, 2 = Core ML completed.
    // No host read of the gather buffers until the corresponding GPU signal.
    void evaluate(uint64_t seq) {
        int result=-1;
        @autoreleasepool {
            @try {
                if (!terminal.load()) {
                    const auto n=counts()[route.expert];
                    if (n < route.min_rows || n > route.rows) {
                        result=1;
                    } else {
                        const auto t=Clock::now();
                        result=predict()?2:-1;
                        nanos.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count());
                    }
                }
            } @catch (NSException* ex) {
                (void)ex;
                result=-1;
            }
        }
        std::lock_guard<std::mutex> lock(publication);
        if (terminal.load() || !pending || ticket!=seq) return;
        if (route.publish && result==2) status()[0]=1;
        outcome.store(result, std::memory_order_release);
        pending=false;
        mi::monotonic_signal_shared_event(done,seq,signals);
    }
    void close(uint64_t expected=0) noexcept {
        std::lock_guard<std::mutex> lock(publication);
        if (expected && (!pending || ticket!=expected)) return;
        terminal.store(true);
        pending=false;
        if (ticket) {
            mi::monotonic_signal_shared_event(ready,ticket,signals);
            mi::monotonic_signal_shared_event(done,ticket,signals);
        }
    }
};

MLModel* load_expert(id<MTLDevice>,const std::string& model,const std::string& cache,
                     unsigned layer,unsigned e,unsigned rows) {
    mi::AneLinearBuildOptions opt;
    opt.model_dir=model;
    opt.format="f16"; opt.rows=int(rows); opt.workers=1;
    opt.packs={mi::qwen4_ane_routed_pack(layer,e)};
    const std::string stem=opt.packs.front().name;
    opt.out_dir=cache+"/ht35/"+stem+"-r"+std::to_string(rows);
    std::string why;
    if (!mi::verify_ane_linear_packs(opt,opt.out_dir,&why)) {
        auto result=mi::build_ane_linear_packs(opt);
        if (!result.ok) throw std::runtime_error("HT35: "+result.error);
    }
    if (!mi::verify_ane_linear_packs(opt,opt.out_dir,&why))
        throw std::runtime_error("HT35 pack verification: "+why);
    const std::string path=opt.out_dir+"/"+stem+"_f16.mlmodelc";
    int n=0; bool conv=false; uint32_t channels=0;
    require35(mi::detect_mil_layout(path,n,conv,&channels) && n==int(rows) && conv && channels==Channels,
              "unexpected routed dimensions");
    MLModelConfiguration* cfg=[MLModelConfiguration new];
    cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    NSError* err=nil;
    MLModel* m=[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]]
                                   configuration:cfg error:&err];
    if (!m) throw std::runtime_error("HT35 cannot load routed pack: "+mi::ane_ns_err_str(err));
    return m;
}
} // namespace

struct Ht35Bridge::Impl {
    Ht35Plan plan;
    std::vector<std::shared_ptr<Lane>> lanes;
    dispatch_queue_t queue=nil;
    MTLSharedEventListener* listener=nil;
    bool stopped=false;
};

Ht35Bridge::Ht35Bridge(id<MTLDevice> dev,const std::string& model,const std::string& cache,
                       const char* spec,unsigned layers):impl_(std::make_unique<Impl>()) {
    auto& state=*impl_;
    auto& p=state.plan;
    p=Ht35Plan::parse(spec,layers);
    state.lanes.resize(layers*Slots);
    if (!p.census) {
        state.queue=dispatch_queue_create("lunamica.ht35.routed",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0));
        state.listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:state.queue];
        require35(state.listener!=nil,"cannot create shared event listener");
    }
    for (unsigned l=0;l<layers;++l) {
        if (!p.census && p.expert[l]<0) continue;
        MLModel* pack=p.census ? nil : load_expert(dev,model,cache,l,unsigned(p.expert[l]),p.rows);
        for (unsigned i=0;i<Slots;++i) {
            auto& lane=state.lanes[l*Slots+i];
            lane=std::make_shared<Lane>();
            lane->allocate(dev,p,l,pack);
        }
    }
    std::fprintf(stderr,"[ht35] ready mode=%s rows=%u min=%u layers=%u\n",
        p.census?"census":(p.split?"split":"shadow"),p.rows,p.min_rows,layers);
}
Ht35Bridge::~Ht35Bridge()=default;
void Ht35Bridge::abandon() noexcept {
    if (!impl_ || impl_->stopped) return;
    impl_->stopped=true;
    for (const auto& lane:impl_->lanes) if (lane) lane->close();
}

void Ht35Bridge::encode(Moe& moe,id<MTLCommandBuffer> cb,id<MTLComputeCommandEncoder> __strong& active,
                        const MoeWeights& w,id input,unsigned count,unsigned layer,unsigned slot) {
    auto& state=*impl_;
    require35(!state.stopped && slot<Slots && layer<state.plan.expert.size(),"invalid or retired lane");
    const auto lane=state.lanes[layer*Slots+slot];
    if (!lane) { moe.encode_routed(active,w,input,count); return; }
    require35(!lane->tokens && count && count<=2048,"lane reused before completion");
    lane->tokens=count;
    auto& r=lane->route;
    Ht35Route::prepare(moe,active,w,input,count,r);
    if (state.plan.census) {
        Ht35Route::project(moe,active,w,input,count,true);
        return;
    }
    [active endEncoding]; active=nil;
    const uint64_t seq=lane->arm();
    // This timeout is armed before further command buffers are obtained.
    // Waiting only on the tail would miss a saturated Metal submission queue.
    const std::weak_ptr<Lane> weak=lane;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW,30LL*NSEC_PER_SEC),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        if (auto live=weak.lock()) live->close(seq);
    });
    [cb encodeSignalEvent:lane->ready value:seq];
    @try {
        [lane->ready notifyListener:state.listener atValue:seq block:^(id<MTLSharedEvent>,uint64_t) {
            lane->evaluate(seq);
        }];
    } @catch (NSException* ex) { throw std::runtime_error("HT35 event: "+mi::ane_ns_ex_str(ex)); }
    active=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    require35(active!=nil,"no projection encoder");
    Ht35Route::project(moe,active,w,input,count,true);
    if (!r.skip) Ht35Route::capture(moe,active,count,r);
    [active endEncoding];active=nil;
    [cb encodeWaitForEvent:lane->done value:seq];
    active=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    require35(active!=nil,"no scatter encoder");
    if (r.skip) Ht35Route::scatter(moe,active,count,r);
}

// Called only after all command buffers for this pair/triple are terminal.
// Emit aggregate counts and norm checks. No hidden states or inputs are logged.
void Ht35Bridge::finish() {
    auto& state=*impl_;
    require35(!state.stopped,"bridge retired");
    std::string records;
    for (size_t i=0;i<state.lanes.size();++i) {
        auto& lane=state.lanes[i];
        if (!lane || !lane->tokens) continue;
        const unsigned l=unsigned(i/Slots), s=unsigned(i%Slots), m=lane->tokens;
        const auto* stats=lane->counts();
        const uint64_t total=std::accumulate(stats,stats+Experts,uint64_t(0));
        require35(total==uint64_t(m)*8 && *std::max_element(stats,stats+Experts)<=m,"invalid top-k histogram");
        if (state.plan.census) {
            std::string line="[ht35] counts "+std::to_string(l)+" "+std::to_string(s)+" "+std::to_string(m);
            for (unsigned e=0;e<Experts;++e) line+=" "+std::to_string(stats[e]);
            records+=line+"\n";
        } else {
            auto& r=lane->route;
            const unsigned n=stats[r.expert];
            const bool selected=state.plan.eligible(n);
            require35(lane->outcome.load(std::memory_order_acquire)==(selected?2:1),
                      "routed evaluation failed or admission mismatch; discard the request");
            if (r.skip) {
                const auto* status=lane->status();
                require35(!status[1] && status[2]==unsigned(selected) && status[0]==unsigned(selected),
                          "invalid or uncommitted expert result");
            }
            double sq=0,ref=0,maxdiff=0;
            if (selected) {
                for (unsigned j=0;j<n;++j) require35(stats[Experts+j]<m*8,"invalid routed slot index");
                if (!r.skip) {
                    const auto* truth=static_cast<const __fp16*>([(id<MTLBuffer>)r.reference contents]);
                    const auto* got=static_cast<const __fp16*>([(id<MTLBuffer>)r.output contents]);
                    for (unsigned j=0;j<n;++j) for (unsigned k=0;k<Channels;++k) {
                        const double a=truth[size_t(j)*Channels+k];
                        const double b=got[size_t(k)*r.out_stride+j];
                        const double diff=a-b;
                        ref+=a*a;
                        sq+=diff*diff;
                        maxdiff=std::max(maxdiff,std::abs(diff));
                    }
                    require35(std::isfinite(ref) && std::isfinite(sq),"nonfinite shadow output");
                }
            }
            char summary[512];
            const int bytes=std::snprintf(summary,sizeof(summary),
                "[ht35] %s layer=%u slot=%u tokens=%u expert=%u count=%u evaluated=%u placed=%u compared=%u core_us=%.3f",
                r.skip?"split":"shadow",l,s,m,r.expert,n,selected?n:0,selected&&r.skip?n:0,
                selected&&!r.skip?n:0,lane->nanos.load()/1000.0);
            require35(bytes>0 && size_t(bytes)<sizeof(summary),"bad telemetry");
            records+=summary;
            if (!r.skip && selected) {
                std::snprintf(summary,sizeof(summary)," sq=%.12g ref=%.12g max=%.9g",sq,ref,maxdiff);
                records+=summary;
            }
            records+="\n";
        }
        lane->tokens=0;
    }
    if (!records.empty()) std::fprintf(stderr,"%s[ht35] batch_done\n",records.c_str());
}
} // namespace q4m
