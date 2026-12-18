// Model-free native mixed MoE regression. Run from the checkout root:
// mkdir -p build-ht
// clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht_moe.mm src/core/{safetensors,metal_ctx}.mm -framework Metal -framework Foundation -o build-ht/ht_moe
// MOMETAL_NO_BINARCHIVE=1 build-ht/ht_moe [--full]
#include "qwen4_moe.mm"
#include "embedded_metallib.hpp"
#include <bit>
#include <cmath>
#include <cstring>

// Exercise the regular source fallback without an embedded archive.
namespace mi {
const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return nullptr; }
const EmbeddedMetallib* embedded_metallibs_end() noexcept { return nullptr; }
}

namespace {
using namespace q4m;

void require(bool ok, const char* note) {
    if (!ok) throw std::runtime_error(note);
}
uint16_t bf(float value) { return uint16_t(std::bit_cast<uint32_t>(value) >> 16); }
float fp(uint16_t value) { return std::bit_cast<float>(uint32_t(value) << 16); }

id<MTLBuffer> make_buf(id<MTLDevice> dev, size_t n) {
    auto b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    require(b != nil, "allocation");
    return b;
}

mi::TensorView tensor(id<MTLDevice> dev, mi::DType dt, std::vector<int64_t> shape) {
    mi::TensorView t;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.nbytes = size_t(t.numel()) * (dt == mi::DType::U32 ? 4u : 2u);
    t.offset = 4; // deliberately not 16-byte aligned
    t.buffer = make_buf(dev, t.nbytes + t.offset);
    t.host_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)t.buffer contents]) + t.offset;
    return t;
}

template<class T> T* ptr(const mi::TensorView& t) { return (T*)t.host_ptr; }

// The reference generates quantized values independently of either packed representation.
uint32_t sample(uint32_t i, uint32_t salt, uint32_t bits) {
    uint32_t h = i ^ (salt * 0x9E3779B9u);
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h = (h ^ (h >> 15)) * 0x846CA68Bu;
    return (h ^ (h >> 16)) >> (32 - bits);
}
Q4W quant(id<MTLDevice> dev, uint32_t e, uint32_t o, uint32_t i, uint32_t salt) {
    Q4W q;
    q.experts = e; q.out = o; q.in = i; q.bits = e ? 6 : 8;
    auto shape = [&](uint32_t w) {
        std::vector<int64_t> v{o, w};
        if (e) v.insert(v.begin(), e);
        return v;
    };
    q.w = tensor(dev, mi::DType::U32, shape(i * q.bits / 32));
    q.s = tensor(dev, mi::DType::BF16, shape(i / 64));
    q.b = tensor(dev, mi::DType::BF16, shape(i / 64));
    auto* bytes = ptr<uint8_t>(q.w);
    uint32_t acc = 0, nbits = 0;
    for (uint32_t j = 0; j < std::max(1u, e) * o * i; ++j) {
        if (j % 64 == 0) {
            const uint32_t g = j / 64;
            const float sc = (g & 1 ? -1.f : 1.f) * (4 + g % 3) / (e ? 2048.f : 8192.f);
            ptr<uint16_t>(q.s)[g] = bf(sc);
            ptr<uint16_t>(q.b)[g] = bf(-sc * float((1u << (q.bits - 1)) - g % 4));
        }
        acc |= sample(j, salt, q.bits) << nbits;
        nbits += q.bits;
        if (nbits >= 8) { *bytes++ = uint8_t(acc); acc >>= 8; nbits -= 8; }
    }
    require(nbits == 0 && bytes == q.w.host_ptr + q.w.nbytes, "packing length");
    return q;
}

float ref_dot(const Q4W& q, uint32_t row, const __fp16* x, uint32_t salt) {
    double sum = 0;
    for (uint32_t col = 0; col < q.in; ++col) {
        uint32_t t = row * q.in + col;
        float w = fp(ptr<uint16_t>(q.s)[t / 64]) * sample(t, salt, q.bits) + fp(ptr<uint16_t>(q.b)[t / 64]);
        sum += double(x[col]) * w;
    }
    return float(sum);
}

void run(bool full) {
    auto dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "Metal device unavailable");
    auto queue = [dev newCommandQueue];
    Dims d;
    if (!full) { d.E = 64; d.D = 1024; d.I = d.SI = 128; d.K = 4; }
    if (full) d.max_rows = 2048;
    d.mixed_moe = true;
    const uint32_t D = d.D, E = d.E, I = d.I, K = d.K, HC = d.HC;
    MoeWeights w;
    w.router = tensor(dev, mi::DType::BF16, {E,D});
    std::memset(ptr<void>(w.router), 0, w.router.nbytes);
    for (uint32_t e = 0; e < E; ++e) ptr<uint16_t>(w.router)[e * D + e] = bf(1.f);
    w.gate = quant(dev,E,I,D,1); w.up = quant(dev,E,I,D,2); w.down = quant(dev,E,D,I,3);
    w.sh_gate = quant(dev,0,I,D,4); w.sh_up = quant(dev,0,I,D,5); w.sh_down = quant(dev,0,D,I,6);
    w.sh_router.in = D; w.sh_router.out = 1; w.sh_router.bits = 16;
    w.sh_router.w = tensor(dev, mi::DType::BF16, {1,D});
    for (uint32_t i = 0; i < D; ++i) ptr<uint16_t>(w.sh_router.w)[i] = bf((int(i % 13) - 6) / 64.f);

    if (!full) {
        // Re-read a complete layer through the production loader, including
        // the BF16 shared gate with no scale/bias companions.
        mi::SafetensorsStore store;
        auto put = [&](const std::string& key, const mi::TensorView& t) {
            store.add_owned_tensor(dev, "mlp."+key, t.dtype, t.shape, t.host_ptr, t.nbytes);
        };
        auto triple = [&](const std::string& key, const Q4W& q) {
            put(key+".weight", q.w); put(key+".scales", q.s); put(key+".biases", q.b);
        };
        put("gate.weight",w.router);
        triple("switch_mlp.gate_proj",w.gate); triple("switch_mlp.up_proj",w.up);
        triple("switch_mlp.down_proj",w.down); triple("shared_expert.gate_proj",w.sh_gate);
        triple("shared_expert.up_proj",w.sh_up); triple("shared_expert.down_proj",w.sh_down);
        put("shared_expert_gate.weight",w.sh_router.w);
        require(mixed_layout(load_moe(store,"mlp")), "mixed layout not detected");
        triple("shared_expert.up_proj",quant(dev,1,I,D,4)); // unexpected rank + precision
        bool rejected = false;
        try { (void)load_moe(store,"mlp"); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "invalid mixture accepted");
        MoeWeights wrong = w;
        wrong.gate.bits = 4;
        rejected = false;
        try { (void)mixed_layout(wrong); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "partial Q4 fallback");
        require(!mixed_layout(MoeWeights{}), "default Q4 dispatch");
    }

    moe_detail::Core c;
    c.init(dev, d);
    auto xb = make_buf(dev, d.max_rows * D * 2);
    auto yb = make_buf(dev, d.max_rows * D * 4);
    auto hb = make_buf(dev, d.max_rows * D * HC * 4);
    auto ib = make_buf(dev, d.max_rows * HC * 4);
    auto* x = static_cast<__fp16*>(xb.contents);
    auto* y = static_cast<float*>(yb.contents);
    auto* h = static_cast<float*>(hb.contents);
    auto* inj = static_cast<float*>(ib.contents);
    for (uint32_t m = 0; m < d.max_rows; ++m) {
        for (uint32_t i = 0; i < D; ++i)
            x[m * D + i] = i < E ? ((m * 19 + i * 7) % E) / float(E) - 0.5f :
                (int(sample(m * D + i, 7, 8)) - 128) / 256.f;
        for (uint32_t s = 0; s < HC; ++s) inj[m * HC + s] = (int(s) - 1) * 0.25f;
    }
    std::vector<uint32_t> cases{1,2,8,9,33,128,512};
    if (full) cases.push_back(2048);
    for (uint32_t M : cases) @autoreleasepool {
        const bool fuse = M == 1 || M == 8;
        if (M == 2048) {
            // Maximum sort capacity with all tokens choosing the same K experts.
            for (uint32_t m=1; m<M; ++m) std::copy_n(x,E,x+m*D);
        }
        std::fill_n(h, size_t(M) * D * HC, 0.25f);
        std::fill_n(y, size_t(M) * D, NAN);
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoderWithDispatchType:(M & 1) ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        if (fuse) require(c.encode_inject(enc,w,xb,yb,hb,ib,M), "fast decode unavailable");
        else c.encode(enc,w,xb,yb,M);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        double err2 = 0, val2 = 0;
        const auto* indices = static_cast<const uint32_t*>(c.idx.contents);
        const auto* weights = static_cast<const float*>(c.wt.contents);
        for (uint32_t m = 0; m < M; ++m) {
            const auto* in = x + m * D;
            const float* out = y + m * D;
            float gt = 0;
            for (uint32_t i = 0; i < D; ++i) gt += in[i] * fp(ptr<uint16_t>(w.sh_router.w)[i]);
            const float sig = 1.f / (1.f + std::exp(-gt));
            require(std::abs(sig - static_cast<float*>(c.sg.contents)[m]) < 2e-6f, "BF16 shared gate");
            float denom = 0;
            for (uint32_t k = 0; k < K; ++k) denom += std::exp((E - k - 1) / float(E) - .5f);
            for (uint32_t k = 0; k < K; ++k) {
                const auto e = indices[m*K + k];
                require(e < E && in[e] >= (E - K) / float(E) - .5f && (!k || indices[m*K+k-1] < e), "routing");
                require(std::abs(std::exp(float(in[e]))/denom - weights[m*K+k]) < 2e-6f, "softmax");
            }
            for (uint32_t o = 0; o < D; ++o) {
                require(std::isfinite(out[o]), "nonfinite output");
                if (fuse) for (uint32_t s=0; s<HC; ++s)
                    require(std::abs(h[(m*HC+s)*D+o] - (0.25f+inj[m*HC+s]*out[o])) < 1e-6f, "HC injection");
            }
            if (M > 9 && m != 0 && m != M/2 && m+1 != M) continue;
            std::vector<float> ref(D, 0.f);
            for (uint32_t k = 0; k <= K; ++k) {
                const bool sh = k == K;
                uint32_t e = sh ? 0 : indices[m*K+k];
                std::vector<__fp16> mid(I);
                for (uint32_t j=0; j<I; ++j) {
                    const float g = ref_dot(sh?w.sh_gate:w.gate, e*I+j, in, sh?4:1);
                    const float u = ref_dot(sh?w.sh_up:w.up, e*I+j, in, sh?5:2);
                    mid[j] = g/(1.f+std::exp(-g))*u;
                }
                for (uint32_t o=0; o<D; ++o) {
                    const float v = ref_dot(sh?w.sh_down:w.down, e*D+o, mid.data(), sh?6:3);
                    ref[o] += (sh ? sig : weights[m*K+k]) * (M>8 ? float(__fp16(v)) : v);
                }
            }
            for (uint32_t o=0; o<D; ++o) {
                const double diff = ref[o] - out[o];
                err2 += diff * diff; val2 += double(ref[o]) * ref[o];
            }
        }
        const double rel = std::sqrt(err2 / val2);
        std::printf("M=%u fused=%d rel_l2=%.7g GPU=%.3fms\n", M, int(fuse), rel, 1000.*(cb.GPUEndTime-cb.GPUStartTime));
        require(rel < 1e-3, "reference mismatch");
    }
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try { run(argc > 1 && !std::strcmp(argv[1], "--full")); }
        catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
    }
    return 0;
}
