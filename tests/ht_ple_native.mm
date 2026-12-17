// Synthetic safetensors -> Ple::prepare/refill_last -> real Metal PLE -> CPU reference.
// clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -Isrc/core -Isrc/models/qwen4 -Ishaders \
//   -framework Foundation -framework Metal -DHT_PLE_STANDALONE tests/ht_ple_native.mm \
//   src/models/qwen4/qwen4_ple.mm src/core/{metal_ctx,safetensors}.mm -o build/ht_ple_native
// MOMETAL_NO_BINARCHIVE=1 build/ht_ple_native
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_parts.hpp"
#include "qwen4_ple_hash.hpp"
#include "json.hpp"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
#ifdef HT_PLE_STANDALONE
#include "embedded_metallib.hpp"
namespace mi {
const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return nullptr; }
const EmbeddedMetallib* embedded_metallibs_end() noexcept { return nullptr; }
} // namespace mi
#endif

namespace {
constexpr uint32_t D = 2048, E = 2048, HC = 4, C = HC * D, RD = 128;
const std::string pre = "model.layers.1.ple.";
uint16_t bf(float v) { return uint16_t(std::bit_cast<uint32_t>(v) >> 16); }
uint32_t code(uint32_t h, uint32_t r, uint32_t k, uint32_t bits) {
    return (h*17 + r*11 + k*5 + k/7) & ((1u << bits)-1u);
}
float scale(uint32_t k) { return k < 64 ? 1.0f/32 : 1.0f/64; }
float bias(uint32_t k) { return k < 64 ? -0.75f : -0.5f; }

struct Tables {
    std::string dir;
    Tables() {
        char path[] = "ht_ple_tables.XXXXXXXX";
        if (!mkdtemp(path)) throw std::runtime_error("mkdtemp failed");
        dir = path;
    }
    ~Tables() {
        unlink((dir + "/heads.safetensors").c_str());
        unlink((dir + "/model.safetensors.index.json").c_str());
        rmdir(dir.c_str());
    }
    void write(const q4m::PleHash& hash, uint32_t bits, bool sharded = false, bool malformed = false) const {
        using mi::Json;
        Json::Object header, index;
        std::vector<uint8_t> bytes;
        auto add = [&](const std::string& name, const char* dtype, int64_t rows, int64_t cols, const auto& data) {
            const auto* first = reinterpret_cast<const uint8_t*>(data.data());
            const int64_t start = bytes.size();
            bytes.insert(bytes.end(), first, first + data.size()*sizeof(data[0]));
            Json::Object t;
            t["dtype"] = dtype;
            t["shape"] = Json::Array{rows,cols};
            t["data_offsets"] = Json::Array{start,int64_t(bytes.size())};
            header[name] = std::move(t);
            index[name] = "heads.safetensors";
        };
        for (uint32_t h = 0; h < hash.heads; ++h) {
            const uint32_t rows = hash.sizes[h], words = RD*bits/32;
            std::vector<uint32_t> w(rows * words);
            std::vector<uint16_t> s(rows * 2), b(rows * 2);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t k = 0; k < RD; ++k) {
                    // Pack independently, including 6-bit symbols straddling uint32 boundaries.
                    const uint32_t i = r*words + k*bits/32, off = k*bits%32;
                    const uint32_t v = code(h, r, k, bits);
                    w[i] |= v << off;
                    if (off+bits > 32) w[i+1] |= v >> (32-off);
                }
                for (uint32_t g = 0; g < 2; ++g) {
                    s[2*r+g] = bf(scale(g*64));
                    b[2*r+g] = bf(bias(g*64));
                }
            }
            const auto name = pre + "ple_embedding.ngram_embedding." + (sharded ? "shards." : "") + std::to_string(h);
            add(name + ".weight", "U32", rows, words, w);
            add(name + ".scales", "BF16", rows, 2, s);
            add(name + ".biases", "BF16", rows, malformed && h == 12 ? 1 : 2, b);
        }
        auto raw = Json(header).dump();
        while ((raw.size()+8) % 64) raw += ' ';
        const uint64_t n = raw.size();
        std::ofstream file(dir + "/heads.safetensors", std::ios::binary);
        file.write(reinterpret_cast<const char*>(&n), 8).write(raw.data(), raw.size());
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        Json::Object root;
        root["weight_map"] = std::move(index);
        std::ofstream(dir + "/model.safetensors.index.json") << Json(root).dump();
    }
};

// Exact selectors expose every head and lane to the output. A Q4 interpretation
// of the same Q8 bytes, or a stale projection, gives a different result.
uint32_t select_col(uint32_t row, bool key) { return key ? (row*17 + 31*(row/D)) % E : E-1-row; }
void projections(id<MTLDevice> dev, mi::SafetensorsStore& st, uint32_t bits) {
    auto add = [&](const std::string& name, mi::DType dt, std::vector<int64_t> shape, const auto& v) {
        st.add_owned_tensor(dev, pre + name, dt, shape, v.data(), v.size()*sizeof(v[0]));
    };
    for (bool key : {true, false}) {
        const uint32_t out = key ? C : D, words = E*bits/32, zero = 1u << (bits-1);
        const std::string name = key ? "key_proj" : "value_proj";
        std::vector<uint32_t> w(out * words, bits == 8 ? 0x80808080u : 0x88888888u);
        for (uint32_t row = 0; row < out; ++row) {
            const uint32_t k = select_col(row, key);
            w[row*words+k*bits/32] |= 1u << (k*bits%32);
        }
        add(name+".weight", mi::DType::U32, {out,words}, w);
        add(name+".scales", mi::DType::BF16, {out,E/64}, std::vector<uint16_t>(out*E/64,bf(1)));
        add(name+".biases", mi::DType::BF16, {out,E/64}, std::vector<uint16_t>(out*E/64,bf(-float(zero))));
    }
    for (const char* norm : {"norm_key.weight","norm_query.weight","norm_conv.weight"})
        add(norm, mi::DType::BF16, {C}, std::vector<uint16_t>(C,bf(1)));
    add("conv1d.weight", mi::DType::BF16, {C,4,1}, std::vector<uint16_t>(C*4,0));
}

void run(q4m::Ple& ple, id<MTLCommandQueue> queue, const q4m::PleHash& hash, uint32_t bits, uint32_t m) {
    ple.reset();
    std::vector<int> tokens(m);
    for (uint32_t i = 0; i < m; ++i) tokens[i] = 113 + i*5;
    ple.mark();
    ple.prepare(tokens.data(), m);
    if (m == 3) {
        tokens.back() = 1027;
        ple.refill_last(tokens.data(), m);
    }
    auto h = [queue.device newBufferWithLength:m*C*4 options:MTLResourceStorageModeShared];
    auto* values = static_cast<float*>(h.contents);
    auto input = [](uint32_t i) { return (int(i*97%193)-96)/128.0f; };
    for (uint32_t i = 0; i < m*C; ++i) values[i] = input(i);
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    ple.encode(enc,h,m);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("PLE GPU failed");

    std::vector<int64_t> hist(hash.cfg.ngram_size-1,hash.cfg.eos);
    std::vector<uint32_t> rows(m*hash.heads);
    hash.rows(tokens.data(),m,hist,rows.data());
    double worst = 0;
    for (uint32_t t = 0; t < m; ++t) {
        auto emb = [&](uint32_t i) {
            const uint32_t head = i/RD, k = i%RD;
            return code(head,rows[head*m+t],k,bits)*scale(k)+bias(k);
        };
        for (uint32_t s = 0; s < HC; ++s) {
            double dot = 0, kk = 0, qq = 0;
            for (uint32_t d = 0; d < D; ++d) {
                const double v = emb(select_col(s*D+d,true)), q = input(t*C+s*D+d);
                dot += v*q; kk += v*v; qq += q*q;
            }
            const double g = dot / std::sqrt((kk/D + 1e-6) * (qq/D + 1e-6) * D);
            const double z = g == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(g),1e-6)),g);
            const double gate = 1.0 / (1.0 + std::exp(-z));
            for (uint32_t d = 0; d < D; ++d) {
                const uint32_t i = t*C+s*D+d;
                const double expected = input(i) + gate * emb(select_col(d,false));
                const double err = std::abs(values[i]-expected);
                if (!std::isfinite(err) || err > 5e-4) throw std::runtime_error("PLE mismatch at " + std::to_string(i));
                worst = std::max(worst, err);
            }
        }
    }
    std::printf("PLE Q%u tables M=%u max_abs %.3g OK\n", bits, m, worst);
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            auto dev = MTLCreateSystemDefaultDevice();
            if (!dev) throw std::runtime_error("Metal device required");
            auto queue = [dev newCommandQueue];
            q4m::PleConfig cfg;
            cfg.ngram_vocab_size_base = 17;
            q4m::PleHash hash({cfg.vocab_size, cfg.ngram_vocab_size_base, cfg.seed, cfg.ngram_size,
                               cfg.heads_per_ngram, cfg.ple_index, cfg.eos_token_id});
            q4m::Dims dims;
            dims.max_rows = 33;
            for (uint32_t bits : {4u, 6u}) {
                mi::SafetensorsStore st;
                projections(dev, st, bits == 6 ? 8 : 4);
                Tables tables;
                tables.write(hash,bits);
                q4m::Ple ple;
                ple.init(dev,tables.dir,st,cfg,dims);
                for (uint32_t m : {1u,3u,8u,9u,33u}) run(ple,queue,hash,bits,m);
                if (bits == 4) {
                    Tables shards;
                    shards.write(hash,bits,true);
                    q4m::Ple packed;
                    packed.init(dev,shards.dir,st,cfg,dims);
                    run(packed,queue,hash,bits,9);
                    std::puts("PLE sharded Q4 OK");
                } else {
                    Tables broken;
                    broken.write(hash,bits,false,true);
                    try {
                        q4m::Ple invalid;
                        invalid.init(dev,broken.dir,st,cfg,dims);
                    } catch (const std::runtime_error& e) {
                        if (std::string(e.what()).find("Q6") == std::string::npos) throw;
                        std::puts("PLE malformed Q6 rejected without Q4 fallback OK");
                        continue;
                    }
                    throw std::runtime_error("accepted malformed head 12");
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr,"ht_ple_native: %s\n", e.what());
            return 1;
        }
    }
    return 0;
}
