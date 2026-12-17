// Synthetic Q6 routed / Q8 shared MoE only. No checkpoint, Core ML or inference service.
// After bash scripts/check-lunamica.sh build, from the checkout root:
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht_moe_shared.mm build/libmometal_runtime.a build/libmometal_host.a -flto=thin -mmacosx-version-min=15.0 -framework Metal -framework Foundation -o build/ht_moe_shared
// MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders" build/ht_moe_shared
#define HT_MOE_DISPATCH_TEST 1
#define main ht_moe_component_main
#include "ht_moe.mm"
#undef main
#include <array>

namespace {
using namespace q4m;

void run_shared() {
    auto dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "Metal device unavailable");
    auto queue = [dev newCommandQueue];
    require(queue != nil, "Metal queue unavailable");
    Dims d;
    d.mixed_moe = true;
    d.max_rows = 2048;
    const uint32_t D = d.D, E = d.E, I = d.I, K = d.K;
    setenv("LUNAMICA_MIXED_TILE", "1", 1);
    setenv("LUNAMICA_FAST_MOE", "1", 1);
    MoeWeights w;
    w.router = tensor(dev, mi::DType::BF16, {E, D});
    std::memset(ptr<void>(w.router), 0, w.router.nbytes);
    for (uint32_t e = 0; e < E; ++e) ptr<uint16_t>(w.router)[e * D + e] = bf(1.f);
    w.gate = quant(dev, E, I, D, 1);
    w.up = quant(dev, E, I, D, 2);
    w.down = quant(dev, E, D, I, 3);
    w.sh_gate = quant(dev, 0, I, D, 4);
    w.sh_up = quant(dev, 0, I, D, 5);
    w.sh_down = quant(dev, 0, D, I, 6);
    w.sh_router.in = D;
    w.sh_router.out = 1;
    w.sh_router.bits = 16;
    w.sh_router.w = tensor(dev, mi::DType::BF16, {1, D});
    for (uint32_t i = 0; i < D; ++i) ptr<uint16_t>(w.sh_router.w)[i] = bf((int(i % 13) - 6) / 64.f);

    moe_detail::Core core;
    core.init(dev, d);
    require(core.native.tile64_gu && core.native.tile64_down, "expected actual BM64 pipelines on M4");
    Moe split;
    require(!split.can_route_only(1536), "split before init");
    split.init(dev, d);
    for (uint32_t M : {0u, 1u, 127u, 128u, 255u, 256u, 1535u, 1536u, 1537u, 2048u, 2049u})
        require(split.can_route_only(M) == (M >= 1536 && M <= 2048), "wrong split boundary");
    auto rejects_split = [&](uint32_t rows) {
        bool rejected = false;
        try { core.encode_routed(nil, w, nil, rows); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "unsupported split was accepted");
    };
    for (uint32_t M : {1u, 128u, 1535u, 2049u}) rejects_split(M);
    for (auto member : {&moe_detail::HtMoe::tile_gu, &moe_detail::HtMoe::tile_down,
                        &moe_detail::HtMoe::tile64_gu, &moe_detail::HtMoe::tile64_down}) {
        auto saved = core.native.*member;
        core.native.*member = nil;
        require(!core.can_route_only(1536), "missing pipeline accepted");
        rejects_split(1536);
        core.native.*member = saved;
    }
    auto xb = make_buf(dev, size_t(d.max_rows) * D * 2);
    auto ref = make_buf(dev, size_t(d.max_rows) * D * 4);
    auto out = make_buf(dev, ref.length);
    auto* x = static_cast<__fp16*>(xb.contents);
    // Force both main BM64 work items and the 1..32-row tail kernels. The
    // remaining tokens all choose one group of K experts, with distinct inputs.
    constexpr std::array<uint32_t, 7> sizes{1, 31, 32, 33, 63, 64, 65};
    for (uint32_t m = 0; m < d.max_rows; ++m) {
        uint32_t group = 0, rem = m;
        while (group < sizes.size() && rem >= sizes[group]) rem -= sizes[group++];
        for (uint32_t i = 0; i < D; ++i)
            x[m * D + i] = i < E ? (i / K == group ? 0.25f + (i % K) / 64.f : -0.5f)
                                  : (int(sample(m * D + i, 7, 8)) - 128) / 256.f;
    }

    auto submit = [&](MTLDispatchType type, auto commands) {
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoderWithDispatchType:type];
        try { commands(enc); }
        catch (...) { [enc endEncoding]; throw; }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    };
    auto tail_untouched = [](id<MTLBuffer> buffer, size_t start) {
        auto* bytes = static_cast<const uint8_t*>(buffer.contents);
        return std::all_of(bytes + start, bytes + buffer.length, [](uint8_t b) { return b == 0xff; });
    };
    for (uint32_t M : {1536u, 1537u, 2048u}) {
        for (auto type : {MTLDispatchTypeSerial, MTLDispatchTypeConcurrent}) @autoreleasepool {
            const size_t count = size_t(M) * D;
            const size_t off = split.shared_slot_offset(M);
            require(off == count * K * 2, "wrong shared slot offset");
            auto slots = (id<MTLBuffer>)split.shared_slot_buf();
            std::memset(slots.contents, 0xff, slots.length);
            std::memset(out.contents, 0xff, out.length);
            submit(type, [&](id<MTLComputeCommandEncoder> enc) { core.encode(enc, w, xb, ref, M); });
            require(core.observed_gu == core.native.tile64_gu, "full reference must use BM64");
            const auto* lists = static_cast<const uint32_t*>(core.nitems.contents);
            require(lists[0] && lists[1], "missing BM64 main list or BM32 tail list");
            submit(type, [&](id<MTLComputeCommandEncoder> enc) { split.encode_routed(enc, w, xb, M); });
            require(!std::memcmp(slots.contents, core.slots.contents, off), "routed outputs differ");
            require(tail_untouched(slots, off), "GPU overwrote external shared slots");

            // Ensure the external split skips the shared intermediate as well as the final projection.
            const size_t mid_start = size_t(M) * K * I * 2;
            std::memset(static_cast<uint8_t*>(core.mid.contents) + mid_start, 0xff, core.mid.length - mid_start);
            submit(type, [&](id<MTLComputeCommandEncoder> enc) { core.encode_routed(enc, w, xb, M); });
            require(tail_untouched(core.mid, mid_start), "shared gate/up still executed");

            // Replay the full GPU's unweighted shared values as an external FP16 result.
            auto* dst = static_cast<uint8_t*>(slots.contents) + off;
            std::memcpy(dst, static_cast<const uint8_t*>(core.slots.contents) + off, count * 2);
            submit(type, [&](id<MTLComputeCommandEncoder> enc) { split.encode_reduce(enc, out, M); });
            require(!std::memcmp(out.contents, ref.contents, count * 4), "split output differs");
            require(tail_untouched(out, count * 4), "reduction wrote past last row");

            // An independent row/column pattern detects stale output, slot permutation and
            // duplicate / missing sigmoid application even if two experts happen to agree.
            auto* ext = reinterpret_cast<__fp16*>(dst);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t i = 0; i < D; ++i)
                    ext[m * D + i] = (int((m * 37 + i) % 2048) - 1024) / 2048.f;
            submit(type, [&](id<MTLComputeCommandEncoder> enc) { split.encode_reduce(enc, out, M); });
            auto* routed = static_cast<const __fp16*>(core.slots.contents);
            auto* wt = static_cast<const float*>(core.wt.contents);
            auto* sg = static_cast<const float*>(core.sg.contents);
            auto* y = static_cast<const float*>(out.contents);
            for (uint32_t m = 0; m < M; ++m) {
                float dot = 0;
                for (uint32_t i = 0; i < D; ++i) dot += x[m * D + i] * fp(ptr<uint16_t>(w.sh_router.w)[i]);
                require(std::abs(1.f / (1.f + std::exp(-dot)) - sg[m]) < 2e-6f, "BF16 shared gate");
                for (uint32_t i = 0; i < D; ++i) {
                    float acc = 0;
                    for (uint32_t k = 0; k < K; ++k)
                        acc = std::fma(wt[m * K + k], float(routed[(m * K + k) * D + i]), acc);
                    acc = std::fma(sg[m], float(ext[m * D + i]), acc);
                    require(std::isfinite(acc) && std::abs(y[m * D + i] - acc) <= 2e-6f, "CPU reduction mismatch");
                }
            }
            std::printf("split M=%u %s, native exact + %zu scalar comparisons\n",
                        M, type == MTLDispatchTypeSerial ? "serial" : "concurrent", count);
        }
    }
}
}

int main() {
    @autoreleasepool {
        try { run_shared(); }
        catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
    }
    return 0;
}
