// Weight-free GPU vs CPU parity at the Qwen4 HC dimensions. Run from the repository root:
// clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -Isrc/core -Isrc/models/qwen4 -Ishaders \
//   -framework Foundation -framework Metal -DHT_HC_STANDALONE tests/ht_hc_bf16.mm \
//   src/models/qwen4/qwen4_hc.mm src/core/{metal_ctx,safetensors}.mm -o build/ht_hc_bf16
// MOMETAL_NO_BINARCHIVE=1 build/ht_hc_bf16
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_parts.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifdef HT_HC_STANDALONE
// Same empty table as CMake on hosts with only a runtime Metal compiler.
#include "embedded_metallib.hpp"
namespace mi {
const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return nullptr; }
const EmbeddedMetallib* embedded_metallibs_end() noexcept { return nullptr; }
} // namespace mi
#endif

namespace {
constexpr uint32_t D = 2048, HC = 4, R = 256, K = D * HC;
constexpr float eps = 1e-6f;
using Buffer = id<MTLBuffer>;

Buffer shared(id<MTLDevice> dev, size_t bytes) {
    Buffer b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("test buffer allocation failed");
    return b;
}

mi::TensorView tensor(id<MTLDevice> dev, std::mt19937& rnd, uint32_t rows, uint32_t cols, float bias, float scale) {
    // Exercise non-vector-aligned views, including down rows R..R+HC-1.
    mi::TensorView t;
    t.offset = 4;
    t.nbytes = size_t(rows) * cols * 2;
    t.dtype = mi::DType::BF16;
    t.shape = {rows, cols};
    Buffer b = shared(dev, t.offset + t.nbytes);
    t.buffer = b;
    t.host_ptr = static_cast<uint8_t*>(b.contents) + t.offset;
    auto* data = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(b.contents) + t.offset);
    std::uniform_real_distribution<float> u(-scale, scale);
    for (size_t i = 0; i < t.nbytes / 2; ++i)
        data[i] = uint16_t(std::bit_cast<uint32_t>(bias + u(rnd)) >> 16);
    return t;
}

q4m::HcWeights weights(id<MTLDevice> dev, std::mt19937& rnd, bool combine) {
    q4m::HcWeights w;
    w.norm = tensor(dev, rnd, 1, K, 1, 0.35f);
    w.norm.shape = {K};
    w.down.in = K;
    w.down.out = combine ? R + HC : R;
    w.down.w = tensor(dev, rnd, w.down.out, K, 0, 0.06f);
    w.up.in = R;
    w.up.out = K;
    w.up.w = tensor(dev, rnd, K, R, 0, 0.25f);
    // This standalone test also builds against the pre-BF16 Q4W header.
    auto set_bits = [](auto& q) { if constexpr (requires { q.bits; }) q.bits = 16; };
    set_bits(w.down);
    set_bits(w.up);
    return w;
}

double bf(const mi::TensorView& t, size_t i) {
    uint16_t bits;
    std::memcpy(&bits,static_cast<const uint8_t*>(t.host_ptr)+2*i,sizeof(bits));
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

void check(double actual, double expected, double tolerance, const char* what, uint32_t i) {
    if (std::isfinite(actual) && std::abs(actual - expected) <= tolerance) return;
    std::fprintf(stderr, "%s[%u] got %.9g expected %.9g\n", what, i, actual, expected);
    throw std::runtime_error("HC mismatch");
}

void reference(const q4m::HcWeights& w, const float* h, const __fp16* x, const float* inj) {
    std::vector<double> n(K), a(R);
    for (uint32_t s = 0; s < HC; ++s) {
        double ss = 0;
        for (uint32_t d = 0; d < D; ++d) ss += double(h[s*D+d]) * h[s*D+d];
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t k = s*D; k < (s+1)*D; ++k) n[k] = h[k] * inv * bf(w.norm, k);
    }
    auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (uint32_t j = 0; j < w.down.out; ++j) {
        double v = 0;
        for (uint32_t k = 0; k < K; ++k) v += bf(w.down.w, j*K+k) * n[k];
        v /= HC;
        if (j < R) a[j] = v * sigmoid(v);
        else check(inj[j-R], 2 * sigmoid(v), 1e-3, "inject", j-R);
    }
    for (uint32_t d = 0; d < D; ++d) {
        double sum = 0;
        for (uint32_t s = 0; s < HC; ++s) {
            const uint32_t row = s*D+d;
            double u = 0;
            for (uint32_t j = 0; j < R; ++j) u += bf(w.up.w, row*R+j) * a[j];
            sum += sigmoid(u) * n[row];
        }
        check(x[d], sum / HC, 1.5e-3, "x", d);
    }
}

void run(q4m::HyperConn& hc, id<MTLCommandQueue> q, const q4m::HcWeights& w, const q4m::HcWeights& final,
         uint32_t m, MTLDispatchType type) {
    Buffer h = shared(q.device, m*K*4), y = shared(q.device, m*D*4), inj = shared(q.device, m*HC*4);
    Buffer x = shared(q.device, m*D*2);
    auto* hp = static_cast<float*>(h.contents);
    auto* yp = static_cast<float*>(y.contents);
    auto* ip = static_cast<float*>(inj.contents);
    auto* xp = static_cast<__fp16*>(x.contents);
    std::mt19937 rnd(1234 + m);
    std::uniform_real_distribution<float> u(-1, 1);
    std::vector<float> expected(m*K);
    for (uint32_t i = 0; i < m*K; ++i) hp[i] = expected[i] = i < D ? 0 : u(rnd) * (1 + i / D % HC);
    for (uint32_t i = 0; i < m*D; ++i) yp[i] = u(rnd);
    for (int stage = 0; stage < 4; ++stage) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        auto enc = [cb computeCommandEncoderWithDispatchType:type];
        if (stage == 0) hc.encode_mix(enc, w, h, x, inj, m);
        if (stage == 1 || stage == 3) {
            for (uint32_t i = 0; i < m*K; ++i) expected[i] += yp[(i/K)*D+i%D] * ip[i/D];
            if (stage == 1) hc.encode_inject_mix(enc, w, h, y, x, inj, m);
            else hc.encode_inject(enc, h, y, inj, m);
        }
        if (stage == 2) hc.encode_final(enc, final, h, x, m);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal command failed");
        for (uint32_t i = 0; i < m*K; ++i) check(hp[i], expected[i], 1e-6, "h", i);
        if (stage == 3) continue;
        for (uint32_t i = 0; i < m; ++i)
            reference(stage == 2 ? final : w, hp + i*K, xp + i*D, stage == 2 ? nullptr : ip + i*HC);
    }
    std::printf("BF16 HC mix / inject_mix / final / inject M=%u %s OK\n", m, type == MTLDispatchTypeSerial ? "serial" : "concurrent");
}
// Synthetic Q4 projections with zero scales/biases should yield unit inject
// and a constant 0.5 output for an all-ones residual and norm.
void q4_smoke(q4m::HyperConn& hc, id<MTLCommandQueue> q, std::mt19937& rnd) {
    q4m::HcWeights w;
    w.norm = tensor(q.device, rnd, 1, K, 1, 0);
    w.norm.shape = {K};
    auto zero_q4 = [&](q4m::Q4W& p, uint32_t out, uint32_t in) {
        p.out = out;
        p.in = in;
        p.w.dtype = mi::DType::U32;
        p.w.shape = {out, in/8};
        p.w.nbytes = size_t(out) * in / 2;
        Buffer packed = shared(q.device, p.w.nbytes);
        std::memset(packed.contents, 0, p.w.nbytes);
        p.w.buffer = packed;
        p.s = tensor(q.device, rnd, out, in/64, 0, 0);
        p.b = tensor(q.device, rnd, out, in/64, 0, 0);
    };
    zero_q4(w.down, R + HC, K);
    zero_q4(w.up, K, R);
    for (uint32_t m : {1u, 3u, 9u}) {
        Buffer h = shared(q.device, m*K*4), inj = shared(q.device, m*HC*4), x = shared(q.device, m*D*2);
        std::fill_n(static_cast<float*>(h.contents), m*K, 1.0f);
        auto cb = [q commandBuffer];
        auto enc = [cb computeCommandEncoder];
        hc.encode_mix(enc, w, h, x, inj, m);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Q4 Metal command failed");
        for (uint32_t i = 0; i < m*HC; ++i) check(static_cast<float*>(inj.contents)[i], 1, 1e-6, "Q4 inject", i);
        for (uint32_t i = 0; i < m*D; ++i) check(static_cast<__fp16*>(x.contents)[i], 0.5, 1e-3, "Q4 x", i);
        std::printf("Q4 HC mix M=%u OK\n", m);
    }
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            auto dev = MTLCreateSystemDefaultDevice();
            if (!dev) throw std::runtime_error("Metal device required");
            auto queue = [dev newCommandQueue];
            std::mt19937 rnd(704);
            auto w = weights(dev, rnd, true);
            auto final = weights(dev, rnd, false);
            q4m::HyperConn hc;
            q4m::Dims dims;
            dims.max_rows = 65;
            hc.init(dev, dims);
            auto mixed = w;
            mixed.up.w.dtype = mi::DType::U32;
            try {
                hc.encode_mix(nil, mixed, nil, nil, nil, 0);
                throw std::runtime_error("mixed BF16 and Q4 HC was accepted");
            } catch (const std::invalid_argument&) {}
            hc.encode_mix(nil, w, nil, nil, nil, 0);
            for (uint32_t rows : {1u, 3u, 8u, 9u, 17u, 32u, 33u, 65u})
                run(hc, queue, w, final, rows, rows % 3 == 0 ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent);
            q4_smoke(hc, queue, rnd);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ht_hc_bf16: %s\n", e.what());
            return 1;
        }
    }
    return 0;
}
