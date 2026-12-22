// Standalone synthetic projection lifecycle check. Run tests/ht35_projection.py.
#import <CoreML/CoreML.h>
#include "qwen4_ane.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using A = q4m::AneProj;
enum class Fault { None, ObjectiveC, Cpp, Backing, BadInput, Hold };
std::atomic<Fault> fault{Fault::None};
dispatch_semaphore_t entered = dispatch_semaphore_create(0);
dispatch_semaphore_t resume = dispatch_semaphore_create(0);
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void wait_for(dispatch_semaphore_t s) {
    check(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5*NSEC_PER_SEC)), "test timeout");
}
}

namespace q4m {
void projection_test_call(id<MLFeatureProvider> __strong& provider, MLPredictionOptions* __strong& options) {
    switch (fault.exchange(Fault::None)) {
        case Fault::ObjectiveC: [NSException raise:@"TestException" format:@"test projection"]; break;
        case Fault::Cpp: throw std::runtime_error("test projection");
        case Fault::Backing: options = [MLPredictionOptions new]; break;
        case Fault::BadInput: provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{} error:nil]; break;
        case Fault::Hold: dispatch_semaphore_signal(entered); wait_for(resume); break;
        case Fault::None: break;
    }
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            const bool timeout = argc == 9 && std::string(argv[1]) == "serve";
            check(argc == 2 || timeout, "expected synthetic pack directory");
            if (timeout)
                setenv("LUNAMICA_HT35_LOCAL_DEADLINE_PID", std::to_string(getpid()).c_str(), 1);
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            check(dev != nil, "Metal required");
            const uint32_t channels[A::PLANES] = {16, 16, 16, 16, 16};
            A a(dev, argv[timeout ? 2 : 1], "f16", {false}, channels, 96, true, 32, 0, true);
            check(a.subs() == 3 && a.rows() == 32 && a.has_sh() && a.has_out(), "fixture shape");
            const auto configured = std::getenv("LUNAMICA_HT35_PROJ_WORKERS");
            const auto serial = a.routed_queue();
            check(bool(serial) == bool(configured), "missing or unexpected worker queue");
            auto send = [&](int slot, A::PackKind kind, bool ready = true) {
                const auto in = a.next_gpu_value(slot), out = a.next_ane_value(slot);
                a.submit(0, slot, 3, in, out, kind);
                if (ready) [(id<MTLSharedEvent>)a.gpu_event(slot) setSignaledValue:in];
                return out;
            };
            auto wait = [&](int slot, uint64_t value) {
                check([(id<MTLSharedEvent>)a.ane_event(slot) waitUntilSignaledValue:value timeoutMS:5000],
                      "projection never published");
            };
            if (timeout) {
                // The dedicated child is expected to exit 124 while the worker
                // owns this plane. Returning from this wait is always a failure.
                fault = Fault::Hold;
                const auto at = send(0, A::PACK_IN);
                wait_for(entered);
                a.release_waits();
                const bool released = [(id<MTLSharedEvent>)a.ane_event(0) waitUntilSignaledValue:at timeoutMS:2000];
                dispatch_semaphore_signal(resume);
                check(!released, "published a plane still owned by a cancelled worker");
                throw std::runtime_error("cancelled worker exceeded the test deadline");
            }
            auto batch = [&](bool same) {
                const auto before = a.completed();
                uint64_t ends[3];
                for (int s=0; s<3; ++s) {
                    const auto kind = same ? A::PACK_IN : A::PackKind(s);
                    for (int b=0; b<3; ++b) {
                        id<MTLBuffer> in = a.buffer(kind == A::PACK_OUT ? A::IN_OUT : A::IN_X, s, b);
                        static_cast<__fp16*>(in.contents)[0] = float(1+3*s+b)/16;
                    }
                    ends[s] = send(s, kind);
                }
                for (int s=0; s<3; ++s) wait(s, ends[s]);
                check(a.take_error().empty() && a.completed() == before+9, "lost prediction");
                for (int s=0; s<3; ++s) for (int b=0; b<3; ++b) {
                    id<MTLBuffer> out = a.buffer(same || !s ? A::OUT_GDN : A::OUT_D, s, b);
                    const float x = float(1+3*s+b)/16;
                    const float y = static_cast<const __fp16*>(out.contents)[0];
                    check(std::abs(y - x*x/(1+std::exp(-x))) < 0.001f, "wrong output slot or sub-block");
                }
            };
            batch(false);
            batch(true);
            if (!std::getenv("LUNAMICA_HT35_PROJ_WORKERS")) return 0;
            for (auto f : {Fault::ObjectiveC, Fault::Cpp, Fault::Backing, Fault::BadInput}) {
                const auto before = a.completed();
                fault = f;
                wait(0, send(0, A::PACK_IN));
                const auto why = a.take_error();
                check(!why.empty() && a.completed() == before, "failure reported as success");
                check(why.find(f == Fault::Backing ? "backing" : f == Fault::BadInput ? "slot=0" : "test projection")
                          != std::string::npos,
                      "wrong prediction error");
                a.abandon();
                check(a.usable(), "failed to drain after exception");
            }
            // Hold an admitted call open and cancel queued work. Its output
            // event must not advance until that call has left the IOSurface.
            fault = Fault::Hold;
            const auto at = send(0, A::PACK_IN);
            wait_for(entered);
            // A 1-worker run puts routed work on the very same queue.
            // A queued marker must not pass the held projection.
            dispatch_semaphore_t marker = dispatch_semaphore_create(0);
            if (*configured == '1') {
                dispatch_async(serial, ^{ dispatch_semaphore_signal(marker); });
                check(dispatch_semaphore_wait(marker, dispatch_time(DISPATCH_TIME_NOW, 30*NSEC_PER_MSEC)) != 0,
                      "routed task overlapped the only worker");
            }
            send(1, A::PACK_IN, false);
            a.release_waits();
            check(!a.usable() && [(id<MTLSharedEvent>)a.ane_event(0) signaledValue] < at, "early publication");
            dispatch_semaphore_signal(resume);
            a.abandon();
            if (*configured == '1') wait_for(marker);
            check(a.usable(), "failed to drain cancelled work");
            wait(0, at);
            batch(false);
            std::puts("PASS projection bounds, exceptions, backing, cancellation and reuse");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
