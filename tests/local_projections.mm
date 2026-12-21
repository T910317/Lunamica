// Synthetic FP16 planes only. No server or user model.
#import <CoreML/CoreML.h>
#import <Metal/Metal.h>
#include "qwen4_ane.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using A = q4m::AneProj;
std::atomic<int> started{0}, callbacks{0}, hold{0};
enum class Fault { none, method, exception, backing, input };
std::atomic<Fault> fault{Fault::none};
dispatch_semaphore_t blocked = dispatch_semaphore_create(0), resume = dispatch_semaphore_create(0);
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
void await_event(dispatch_semaphore_t event) {
    check(!dispatch_semaphore_wait(event, dispatch_time(DISPATCH_TIME_NOW, 8*NSEC_PER_SEC)), "hold timeout");
}
void checkpoint(int value) {
    if (value == hold.load()) {
        dispatch_semaphore_signal(blocked);
        await_event(resume);
    }
}
}
namespace q4m {
void projection_test_skipped() {}
void projection_test_callback() { checkpoint(++callbacks); }
void projection_test_call(id<MLFeatureProvider> __strong& provider, MLPredictionOptions* __strong& options) {
    checkpoint(++started);
    switch (fault.exchange(Fault::none)) {
        case Fault::none: return;
        case Fault::method: [NSException raise:@"Synthetic" format:@"not-for-logs"]; break;
        case Fault::exception: throw std::runtime_error("not-for-logs");
        case Fault::backing: options = [MLPredictionOptions new]; break;
        case Fault::input:
            provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{} error:nil];
            break;
    }
}
std::chrono::milliseconds projection_test_drain_budget() { return std::chrono::seconds(5); }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            check(argc==3, "fixture and expected mode required");
            const bool legacy=std::string(argv[2])=="async", shared=std::string(argv[2])=="shared";
            const uint32_t channels[A::PLANES]={16,16,16,16,16};
            id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
            check(dev!=nil,"Metal required");
            A a(dev,argv[1],"f16",{false},channels,256,true,32,0,true);
            check(a.rows()==32 && a.subs()==8 && a.has_sh() && a.has_out(), "pack shape");
            check(a.routed_queue()==nil, "unexpected route queue");
            auto send=[&](int s,A::PackKind k,int n) {
                for (int b=0; b<n; ++b) {
                    id<MTLBuffer> in=a.buffer(k==A::PACK_OUT?A::IN_OUT:A::IN_X,s,b);
                    static_cast<__fp16*>(in.contents)[0]=float(1+s*8+b)/32;
                }
                const auto start=a.next_gpu_value(s), end=a.next_ane_value(s);
                a.submit(0,s,n,start,end,k);
                [(id<MTLSharedEvent>)a.gpu_event(s) setSignaledValue:start];
                return end;
            };
            auto verify=[&](int s,A::PackKind k,int n,uint64_t v) {
                check([(id<MTLSharedEvent>)a.ane_event(s) waitUntilSignaledValue:v timeoutMS:6000],"missing signal");
                for (int b=0; b<n; ++b) {
                    id<MTLBuffer> out=a.buffer(k==A::PACK_IN?A::OUT_GDN:A::OUT_D,s,b);
                    const float x=float(1+s*8+b)/32;
                    const float y=static_cast<const __fp16*>(out.contents)[0];
                    check(std::abs(y-x*x/(1+std::exp(-x)))<.001f,"wrong output");
                }
            };
            // The last sub-block is alive. Submissions to this MLModel on
            // other slots must not enter its synchronous method concurrently.
            hold=8;
            const auto first=send(0,A::PACK_SH,8);
            await_event(blocked);
            a.report_stall(3,0,1);
            check([(id<MTLSharedEvent>)a.ane_event(0) signaledValue]<first,"published live plane");
            auto second=send(1,A::PACK_SH,8), third=send(2,A::PACK_SH,8);
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            const int progress=started.load();
            dispatch_semaphore_signal(resume);
            verify(0,A::PACK_SH,8,first);
            verify(1,A::PACK_SH,8,second);
            verify(2,A::PACK_SH,8,third);
            check(a.completed()==24 && a.take_error().empty(),"incomplete shared work");
            std::printf("sync=%d async=%d while-held=%d\n",started.load(),callbacks.load(),progress);
            check(legacy ? started==0 && callbacks==24 : progress==8 && started==24 && callbacks==0,
                  "unexpected dispatch for shared expert");
            hold=0;
            for (int n=1; n<=8; ++n)
                for (A::PackKind k:{A::PACK_IN,A::PACK_OUT,A::PACK_SH})
                    verify(0,k,n,send(0,k,n));
            const int sync=legacy?0:(shared?60:132);
            check(started==sync && callbacks==132-sync && a.completed()==132,"wrong dispatch scope");
            check(a.take_error().empty(),"projection failed");
            if (!legacy) {
                hold=started.load()+1;
                const auto v=send(0,A::PACK_SH,8);
                await_event(blocked);
                a.release_waits();
                const bool early=[(id<MTLSharedEvent>)a.ane_event(0) signaledValue]>=v;
                dispatch_semaphore_signal(resume);
                a.abandon();
                check(!early && a.usable() && a.completed()==133,"cancel released live work or skipped drain");
                hold=0;
                verify(0,A::PACK_SH,1,send(0,A::PACK_SH,1));
                check(a.take_error().empty() && a.completed()==134,"wrong recovery");
                // The app uses a dedicated queue and must not surface raw driver errors.
                for (const Fault f : {Fault::method, Fault::exception, Fault::backing, Fault::input}) {
                    const auto done=a.completed();
                    const int entered=started;
                    fault=f;
                    const auto end=send(1,A::PACK_SH,8);
                    check([(id<MTLSharedEvent>)a.ane_event(1) waitUntilSignaledValue:end timeoutMS:6000],
                          "failed projection left a waiting slot");
                    check(a.take_error()=="qwen4 projection failed" && a.completed()==done &&
                          started==entered+1, "unfiltered error or retry after failure");
                    a.abandon();
                    check(a.usable(),"completed failure did not drain");
                    verify(1,A::PACK_SH,1,send(1,A::PACK_SH,1));
                    check(a.take_error().empty() && a.completed()==done+1,"stale failure on reuse");
                }
                std::puts("PASS four dedicated projection faults and recovery");
            }
            std::printf("PASS %s controlled dispatch, held writer and n=1..8\n",argv[2]);
        } catch (const std::exception& e) {
            std::fprintf(stderr,"FAIL %s\n",e.what());
            return 1;
        }
    }
}
