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
#include <mach/mach_time.h>
#include <stdexcept>

namespace q4m {
namespace {
constexpr unsigned Channels=2048, Experts=256, Slots=3;
using Clock = std::chrono::steady_clock;
void require35(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string("HT35: ") + message);
}
double host_time() {
    static const double factor=[] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return 1e-9*double(info.numer)/double(info.denom);
    }();
    return double(mach_absolute_time())*factor;
}
struct Lane {
    Ht35Route route;
    mi::AneIoPlane in[4], out[4];
    MLModel* model=nil;
    id<MLFeatureProvider> features[4]={};
    MLPredictionOptions* options[4]={};
    id<MTLSharedEvent> ready=nil, done=nil;
    id<MTLCommandBuffer> producer=nil, joiner=nil;
    double encoded=0,callback=0,published=0;
    uint64_t ticket=0;
    uint32_t tokens=0;
    std::mutex signals, publication;
    bool pending=false;
    std::atomic<bool> terminal{false};
    std::atomic<int> outcome{0};
    std::atomic<uint64_t> nanos{0};

    ~Lane() {
        for(auto& x:in) mi::destroy_ane_io_plane(x);
        for(auto& x:out) mi::destroy_ane_io_plane(x);
    }
    const uint32_t* counts() const {
        return static_cast<const uint32_t*>([(id<MTLBuffer>)route.stats contents]);
    }
    bool predict(unsigned b) {
        NSError* err=nil;
        id<MLFeatureProvider> answer=[model predictionFromFeatures:features[b] options:options[b] error:&err];
        return answer && !err && mi::same_backing_iosurface(
            [answer featureValueForName:@"y"].multiArrayValue.pixelBuffer, out[b].pixel_buffer);
    }
    void allocate(id<MTLDevice> dev, const Ht35Plan& p, unsigned layer, MLModel* pack) {
        route.stats=[dev newBufferWithLength:sizeof(uint32_t)*(Experts+(p.census ? 0 : p.rows+4))
                                    options:MTLResourceStorageModeShared];
        require35(route.stats != nil, "missing route statistics buffer");
        if (p.census) return;
        model=pack;
        route.expert=static_cast<unsigned>(p.expert[layer]);
        route.rows=p.rows;
        route.min_rows=p.min_rows;
        route.skip=p.split;
        const unsigned height=p.rows/p.blocks();
        route.block_rows = p.blocks()>1 ? height : 0;
        route.item_stats = true;
        route.gain=p.gain;
        for(unsigned b=0;b<p.blocks();++b) {
            in[b]=mi::create_ane_io_plane(dev,int(height),Channels,true,false,true);
            out[b]=mi::create_ane_io_plane(dev,int(height),Channels,true,false,true);
            const uint32_t is=uint32_t(in[b].bytes_per_row/2),os=uint32_t(out[b].bytes_per_row/2);
            if (!b) {
                route.in_stride=is; route.out_stride=os;
                route.input=in[b].mtl_buffer;route.output=out[b].mtl_buffer;
            } else {
                require35(is==route.in_stride && os==route.out_stride,"expert block stride mismatch");
                route.extra_input[b-1]=in[b].mtl_buffer;
                route.extra_output[b-1]=out[b].mtl_buffer;
            }
        }
        if (p.split) {
            route.publish=[dev newBufferWithLength:3*sizeof(uint32_t) options:MTLResourceStorageModeShared];
            require35(route.publish!=nil,"missing completion buffer");
        }
        if (!p.split) {
            route.reference=[dev newBufferWithLength:size_t(Channels)*p.rows*2 options:MTLResourceStorageModeShared];
            route.weights=[dev newBufferWithLength:size_t(p.rows)*sizeof(float) options:MTLResourceStorageModeShared];
            route.norm=[dev newBufferWithLength:2048*sizeof(float) options:MTLResourceStorageModeShared];
            require35(route.reference && route.weights && route.norm, "no shadow buffer");
        }
        ready=[dev newSharedEvent]; done=[dev newSharedEvent];
        for(unsigned b=0;b<p.blocks();++b) {
            NSError* error=nil;
            MLFeatureValue* x=[MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)in[b].multi_array];
            features[b]=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&error];
            options[b]=[MLPredictionOptions new];
            options[b].outputBackings=@{@"y":(MLMultiArray*)out[b].multi_array};
            require35(ready && done && features[b] && options[b] && model && !error, "cannot prepare expert");
            require35(predict(b),"warm-up failed or output backing changed");
        }
    }
    // CPU publishes exactly once per generation. On expiry the GPU can clear
    // the skipped slots without accessing an in-flight Core ML output surface.
    uint32_t* status() const {return static_cast<uint32_t*>([(id<MTLBuffer>)route.publish contents]);}
    uint64_t arm() {
        std::lock_guard<std::mutex> lock(publication);
        require35(!pending && !terminal.load(),"retired lane");
        pending=true;
        encoded=host_time(); callback=published=0;
        if (route.publish) std::fill_n(status(),3,0u);
        outcome.store(0); nanos.store(0);
        return ++ticket;
    }
    // 1 = full GPU for an empty, small or overflowing bucket, 2 = Core ML completed.
    // No host read of the gather buffers until the corresponding GPU signal.
    void evaluate(uint64_t seq) {
        const double entered=host_time();
        int result=-1;
        @autoreleasepool {
            @try {
                if (!terminal.load()) {
                    const auto n=counts()[route.expert];
                    if (n < route.min_rows || n > route.rows) {
                        result=1;
                    } else {
                        const auto t=Clock::now();
                        result=2;
                        const unsigned height=route.rows/route.blocks();
                        for(unsigned b=0;b<(n+height-1)/height;++b) {
                            if (terminal.load() || !predict(b)) {result=-1;break;}
                        }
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
        callback=entered;
        published=host_time();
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
                     unsigned layer,unsigned e,unsigned rows,unsigned gain,bool cpu,bool sg) {
    mi::AneLinearBuildOptions opt;
    opt.model_dir=model;
    opt.format="f16"; opt.rows=int(rows); opt.workers=1;
    opt.packs={mi::qwen4_ane_routed_pack(layer,e,gain,sg)};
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
    cfg.computeUnits=cpu ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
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
                       const char* spec,unsigned layers,dispatch_queue_t worker):impl_(std::make_unique<Impl>()) {
    auto& state=*impl_;
    auto& p=state.plan;
    p=Ht35Plan::parse(spec,layers);
    state.lanes.resize(layers*Slots);
    if (!p.census) {
        // All models in this bridge share one serial listener. Reuse the last
        // projection worker when explicitly bounded. This caps simultaneous
        // prediction calls across the two paths without any semaphore wait
        // from the Metal completion handler. Other blocks on this queue never
        // wait for this callback. Their inputs are ready before admission.
        const auto selected=std::count_if(p.expert.begin(),p.expert.end(),[](int e){return e>=0;});
        require35(selected<=1 || worker!=nil, "multi-layer routing needs bounded Core ML workers");
        state.queue=worker ? worker : dispatch_queue_create("lunamica.ht35.routed",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0));
        state.listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:state.queue];
        require35(state.listener!=nil,"cannot create shared event listener");
    }
    for (unsigned l=0;l<layers;++l) {
        if (!p.census && p.expert[l]<0) continue;
        MLModel* pack=p.census ? nil : load_expert(dev,model,cache,l,unsigned(p.expert[l]),p.rows/p.blocks(),p.gain,p.cpu,p.sg);
        for (unsigned i=0;i<Slots;++i) {
            auto& lane=state.lanes[l*Slots+i];
            lane=std::make_shared<Lane>();
            lane->allocate(dev,p,l,pack);
        }
    }
    std::fprintf(stderr,"[ht35] ready mode=%s rows=%u min=%u layers=%u gain=%u explicit_sigmoid=%u bound_queue=%u\n",
        p.census?"census":(p.split?"split":(p.cpu?"cpu":"shadow")),p.rows,p.min_rows,layers,p.gain,unsigned(p.sg),unsigned(!p.census && worker!=nil));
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
    lane->producer=cb;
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
}

void Ht35Bridge::wait(id<MTLCommandBuffer> cb,unsigned layer,unsigned slot) {
    const auto& lane=impl_->lanes.at(layer*Slots+slot);
    if (!lane || impl_->plan.census) return;
    lane->joiner=cb;
    [cb encodeWaitForEvent:lane->done value:lane->ticket];
}

void Ht35Bridge::scatter(Moe& moe, id<MTLComputeCommandEncoder> enc, unsigned count, unsigned layer, unsigned slot) {
    const auto& lane=impl_->lanes.at(layer*Slots+slot);
    if (lane && lane->route.skip) Ht35Route::scatter(moe,enc,count,lane->route);
}

void Ht35Bridge::reference_norm(Moe& moe,id<MTLComputeCommandEncoder> enc,id y,unsigned count,unsigned layer,unsigned slot) {
    const auto& lane=impl_->lanes.at(layer*Slots+slot);
    if (lane && lane->route.norm) Ht35Route::reference_norm(moe,enc,y,count,lane->route);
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
            const unsigned height=r.rows/r.blocks();
            const unsigned blocks=selected ? (n+height-1)/height : 0;
            unsigned written=0,mask=0;
            if (r.skip) {
                const auto* status=lane->status();
                written=status[2] & 65535u;
                mask=status[2] >> 16;
                require35(!status[1] && status[0]==unsigned(selected) && written==(selected?n:0u) &&
                          mask==((1u<<blocks)-1u), "invalid or incomplete expert publication");
            }
            const auto* work=stats+Experts+r.rows;
            const uint32_t removed=selected&&r.skip?n:0;
            require35(Ht35Plan::valid_work(stats,work,removed),
                      "routed work list mismatch");
            double sq=0,ref=0,maxdiff=0,weighted=0,total_norm=0,peak=0,max_weight=0;
            const auto* norms=static_cast<const float*>([(id<MTLBuffer>)r.norm contents]);
            if (norms) for (unsigned t=0;t<m;++t) {
                require35(std::isfinite(norms[t]) && norms[t]>=0,"invalid layer norm");
                total_norm+=norms[t];
            }
            if (selected) {
                require35(Ht35Plan::valid_slots(stats+Experts,n,m),"duplicate or invalid routed slot");
                if (!r.skip) {
                    const auto* truth=static_cast<const __fp16*>([(id<MTLBuffer>)r.reference contents]);
                    const auto* prob=static_cast<const float*>([(id<MTLBuffer>)r.weights contents]);
                    // For a single routed expert each selected token occurs once.
                    // The metric is for this layer only, before the subsequent residual.
                    for (unsigned j=0;j<n;++j) {
                      const unsigned token=stats[Experts+j]/8;
                      const double w=prob[j];
                      require35(w>=0 && w<=1.00001,"bad routing weight");
                      max_weight=std::max(w,max_weight);
                      double row_error=0;
                      const auto* got=static_cast<const __fp16*>([(id<MTLBuffer>)r.out_plane(j/height) contents]);
                      for (unsigned k=0;k<Channels;++k) {
                        const double a=truth[size_t(j)*Channels+k];
                        const double b=double(__fp16(double(got[size_t(k)*r.out_stride+j%height])/double(1u<<r.gain)));
                        const double diff=a-b;
                        ref+=a*a;
                        row_error+=diff*diff;
                        maxdiff=std::max(maxdiff,std::abs(diff));
                      }
                      sq+=row_error;
                      weighted+=row_error*w*w;
                      if (norms[token]>0) peak=std::max(peak,std::sqrt(row_error*w*w/norms[token]));
                      else require35(row_error*w*w==0,"undefined weighted relative error");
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
            std::snprintf(summary,sizeof(summary),
                " blocks=%u gain=%u gpu_rows=%u drop64=%u drop32=%u keep64=%u keep32=%u",
                blocks, r.gain, m*8-removed,work[0],work[1],work[2],work[3]);
            records+=summary;
            std::snprintf(summary,sizeof(summary),
                " written=%u block_mask=%u cpu_only=%u explicit_sigmoid=%u",
                written,mask,unsigned(state.plan.cpu),unsigned(state.plan.sg));
            records+=summary;
            // Host enqueue-to-callback includes GPU queueing and gathering.
            // Publish lag is only a potential exposed tail: the shared expert
            // may also be pending. Never sum it with concurrent GPU time.
            const double g0=lane->producer.GPUStartTime, g1=lane->producer.GPUEndTime;
            const bool timed=lane->producer!=lane->joiner && g1>=g0 && g0>0 &&
                std::abs(lane->callback-g1)<2 && std::abs(lane->published-g1)<2;
            std::snprintf(summary,sizeof(summary),
                " enqueue_ns=%lld host_ns=%lld tail_ns=%lld projection_ns=%lld",
                std::llround(1e9*(lane->callback-lane->encoded)), std::llround(1e9*(lane->published-lane->callback)),
                timed ? std::llround(1e9*(lane->published-g1)) : -1LL,
                timed ? std::llround(1e9*(g1-g0)) : -1LL);
            records+=summary;
            lane->producer=nil; lane->joiner=nil;
            if (!r.skip && selected) {
                std::snprintf(summary,sizeof(summary),
                    " sq=%.12g ref=%.12g max=%.9g weighted=%.12g total_norm=%.12g peak=%.9g max_weight=%.9g",
                    sq,ref,maxdiff,weighted,total_norm,peak,max_weight);
                records+=summary;
            }
            records+="\n";
        }
        lane->tokens=0;
    }
    if (!records.empty()) std::fprintf(stderr,"%s[ht35] batch_done\n",records.c_str());
}
} // namespace q4m
