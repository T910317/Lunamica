// One deterministic lifecycle probe and a diagnostic for a split K=4096 dot product.
// Only synthetic tensors from ane_event.py. No production endpoint or model is used.
#include "qwen4_ane.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

using A = q4m::AneProj;
static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            check(argc == 2, "expected synthetic pack directory");
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            check(dev != nil, "Metal required");
            const uint32_t channels[A::PLANES] = {2048, 12288, 9216, 2048, 4096};
            A a(dev, argv[1], "f16", {false, true}, channels, 256);
            check(a.rows() == 256 && a.has_out() && a.subs() == 1, "expected 256-row out packs");
            auto run = [&](int slot) {
                id<MTLBuffer> in = a.buffer(A::IN_OUT, slot, 0);
                auto* x = static_cast<__fp16*>(in.contents);
                for (int i = 0; i < 4096; ++i)
                    for (int r = 0; r < 256; ++r) x[i * a.stride(A::IN_OUT) + r] = 1.0;
                id<MTLSharedEvent> input = a.gpu_event(slot), done = a.ane_event(slot);
                uint64_t start = a.next_gpu_value(slot), end = a.next_ane_value(slot);
                a.submit(0, slot, 1, start, end, A::PACK_OUT);
                input.signaledValue = start;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (done.signaledValue < end && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                check(done.signaledValue >= end && a.take_error().empty(), "projection did not complete");
                id<MTLBuffer> out = a.buffer(A::OUT_D, slot, 0);
                auto* y = static_cast<__fp16*>(out.contents);
                const float value = y[0], control = y[a.stride(A::OUT_D)];
                std::printf("K4096 split result=%.8g exact=0.03125 control=%.8g\n", value, control);
                check(control == 1.0f, "invalid fixture or mapping");
                // Ties around 64 in f16 can round to either neighbor on different devices.
                check(value == 0.03125f || value == 0.0f || value == 0.0625f, "unexpected cancellation outcome");
                return value;
            };
            float first = run(0);
            for (int r = 0; r < 2; ++r) {
                uint64_t before = a.completed();
                // Queue work on every slot. Hold its GPU input event back until after timeout release.
                for (int i = 0; i < A::kSlots; ++i)
                    a.submit(0, i, 1, a.next_gpu_value(i), a.next_ane_value(i), A::PACK_OUT);
                a.release_waits();
                bool blocked = !a.usable();
                bool rejected = false;
                try {
                    a.submit(0, 0, 1, a.next_gpu_value(0), a.next_ane_value(0), A::PACK_OUT);
                } catch (const std::runtime_error&) { rejected = true; }
                a.abandon();
                check(blocked && rejected, "released GPU waits without blocking queued or new work");
                check(a.usable() && a.completed() == before, "queue did not drain without prediction");
                check(run(r+1) == first && a.completed() == before + 1, "slot reuse after cleanup");
            }
            std::puts("PASS cancel / drain / reuse on all three slots");
        } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    }
    return 0;
}
