// Optional Qwen4 lm_head LoRA. No environment lookup and no mutation of base weights.
// Keep one instance per model, serialized under the model's existing encoder lock.
#pragma once

#import <Metal/Metal.h>
#include "compute_pass.hpp"
#include "json.hpp"
#include "metal_ctx.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace q4m {

class HtOutputAdapter {
    struct Params {
        uint32_t hidden, vocab, rank;
        float scale;
    };
    struct State {
        mi::SafetensorsStore store;
        mi::TensorView a, b;
        Params p{};
        id<MTLDevice> dev = nil;
        id<MTLComputePipelineState> project = nil, add = nil, reduce = nil;
        id<MTLBuffer> z = nil, parts = nil;
    };
    std::unique_ptr<State> state_;

    static constexpr const char* source_ = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint hidden, vocab, rank; float scale; };
struct Candidate { uint idx; float val; }; // tfc_argmax2 ABI
inline float bf(ushort v) { return as_type<float>(uint(v) << 16u); }

// One threadgroup per row of A. The rank need not be a multiple of 32.
kernel void ht_output_project(const device ushort* a [[buffer(0)]],
                              const device half* x [[buffer(1)]],
                              device float* z [[buffer(2)]],
                              constant Params& p [[buffer(3)]],
                              uint r [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    float acc = 0;
    for (uint d = tid; d < p.hidden; d += 256u)
        acc = fma(bf(a[r*p.hidden+d]), float(x[d]), acc);
    threadgroup float partial[8];
    acc = simd_sum(acc);
    if (lane == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) z[r] = v;
    }
}

// One SIMD group per token. Rebuild maxima from the corrected logits, not
// the original head's partial maxima. Ties select the first finite token.
kernel void ht_output_add(const device ushort* b [[buffer(0)]],
                          const device float* z [[buffer(1)]],
                          device float* logits [[buffer(2)]],
                          device Candidate* parts [[buffer(3)]],
                          constant Params& p [[buffer(4)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[8];
    const uint token = g*8u + sg;
    float acc = 0;
    if (token < p.vocab && p.scale != 0.0f) {
        for (uint r = lane; r < p.rank; r += 32u)
            acc = fma(bf(b[token*p.rank+r]), z[r], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = -INFINITY;
        if (token < p.vocab) {
            v = logits[token];
            if (p.scale != 0.0f) {
                v = fma(p.scale, acc, v);
                logits[token] = v;
            }
        }
        scores[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Candidate best = {0u,-INFINITY};
        for (uint i = 0u; i < 8u; ++i) {
            const float v = scores[i];
            if ((as_type<uint>(v) & 0x7f800000u) != 0x7f800000u && v > best.val)
                best = Candidate{g*8u+i,v};
        }
        parts[g] = best;
    }
}
)MSL";

    static Params parameters(const mi::Json& cfg, uint32_t hidden, uint32_t vocab, float multiplier) {
        // Only support the plain PEFT export. Do not silently ignore options
        // that change scaling, target selection, orientation or bias.
        constexpr std::string_view allowed[] = {
            "auto_mapping", "base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode",
            "init_lora_weights", "lora_alpha", "lora_dropout", "modules_to_save", "peft_type", "r",
            "revision", "target_modules", "task_type"
        };
        for (const auto& kv : cfg.as_object()) {
            if (std::find(std::begin(allowed), std::end(allowed), kv.first) == std::end(allowed))
                throw std::runtime_error("Qwen4 output adapter: unsupported PEFT option " + kv.first);
        }
        const auto& targets = cfg["target_modules"].as_array();
        const int64_t r = cfg["r"].as_int();
        const double alpha = cfg["lora_alpha"].as_double();
        if (hidden != 2048 || vocab != 248320 || cfg["base_model_name_or_path"].as_string() != "Qwen/Qwen4-35B-A3B" ||
            cfg["peft_type"].as_string() != "LORA" || targets.size() != 1 || targets[0].as_string() != "lm_head" ||
            !cfg["inference_mode"].as_bool() || cfg["fan_in_fan_out"].as_bool(true) || cfg["bias"].as_string() != "none" ||
            !cfg["modules_to_save"].is_null() || !cfg["auto_mapping"].is_null() ||
            cfg["lora_dropout"].as_double(-1) != 0 || !cfg["r"].is_int() || r < 1 || r > hidden ||
            !(alpha > 0) || !std::isfinite(alpha) || !std::isfinite(multiplier))
            throw std::runtime_error("Qwen4 output adapter: expected plain inference-only lm_head LoRA");
        const float scale = static_cast<float>(double(multiplier) * alpha / double(r));
        if (!std::isfinite(scale)) throw std::runtime_error("Qwen4 output adapter: scaling overflow");
        return {hidden, vocab, static_cast<uint32_t>(r), scale};
    }

public:
    bool ready() const noexcept { return state_ != nullptr; }

    // Explicit opt-in only. Caller must have disabled draft/verify paths.
    void init(id<MTLDevice> dev, const std::string& dir, uint32_t hidden, uint32_t vocab,
              float multiplier = 1.0f, bool speculative = false) {
        if (!dev || dir.empty() || speculative || ready())
            throw std::invalid_argument("Qwen4 output adapter: need a fresh instance, device, PEFT directory and no speculation");
        auto s = std::make_unique<State>();
        s->dev = dev;
        s->p = parameters(mi::parse_json(mi::read_file_to_string(dir + "/adapter_config.json")), hidden, vocab, multiplier);
        s->store.load_file(dev, dir + "/adapter_model.safetensors", false);
        if (s->store.tensor_count() != 2) throw std::runtime_error("Qwen4 output adapter: expected exactly two tensors");
        auto matrix = [&](const char* key, uint32_t rows, uint32_t cols) {
            const auto& t = s->store.get(key);
            if (!t.valid() || t.dtype != mi::DType::BF16 || t.shape.size() != 2 ||
                t.shape[0] != rows || t.shape[1] != cols || t.nbytes != size_t(rows)*cols*2 || t.offset % 4)
                throw std::runtime_error(std::string("Qwen4 output adapter: bad BF16 matrix ") + key);
            return t;
        };
        s->a = matrix("base_model.model.lm_head.lora_A.weight", s->p.rank, hidden);
        s->b = matrix("base_model.model.lm_head.lora_B.weight", vocab, s->p.rank);

        const char* tag = "ht_output_adapter";
        id lib = mi::MetalContext::compile_source_cached(dev,tag,source_);
        auto hints = mi::PipelineHints::immutable_buffers(1u,true);
        s->project = mi::MetalContext::pipeline_cached(dev,tag,lib,"ht_output_project",hints);
        s->add = mi::MetalContext::pipeline_cached(dev,tag,lib,"ht_output_add",hints);
        id head = mi::MetalContext::load_embedded_library(dev,"tfc_head_m30.metallib");
        s->reduce = mi::MetalContext::pipeline_cached(dev,"tfc_head",head,"tfc_argmax2");
        for (auto pso : {s->project,s->add,s->reduce})
            if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 256)
                throw std::runtime_error("Qwen4 output adapter requires 256 threads and SIMD width 32");
        s->z = [dev newBufferWithLength:s->p.rank * sizeof(float) options:MTLResourceStorageModePrivate];
        s->parts = [dev newBufferWithLength:((vocab + 7u)/8u)*8u options:MTLResourceStorageModePrivate];
        if (!s->z || !s->parts) throw std::runtime_error("Qwen4 output adapter: scratch allocation failed");
        state_ = std::move(s);
    }

    // Exactly one selected FP16 x row and its matching *materialized* FP32
    // logits. Base encode_head_argmax must use skip_logits=false even in greedy
    // mode. All offsets are bytes. The caller owns the encoder and submission.
    void encode(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> logits,
                id<MTLBuffer> argmax, size_t logits_off = 0, size_t argmax_off = 0) const {
        if (!state_) throw std::logic_error("Qwen4 output adapter: not initialized");
        const State& s = *state_;
        auto fits = [&](id<MTLBuffer> b, size_t off, size_t bytes) {
            return b && b.device == s.dev && off % 4 == 0 && off <= b.length && bytes <= b.length - off;
        };
        if (!enc || enc.device != s.dev || x == logits || x == argmax || logits == argmax ||
            !fits(x,x_off,s.p.hidden*2u) || !fits(logits,logits_off,s.p.vocab*4u) || !fits(argmax,argmax_off,4u))
            throw std::invalid_argument("Qwen4 output adapter: invalid selected row buffers");
        mi::ComputePass pass(enc,enc.dispatchType == MTLDispatchTypeConcurrent);
        const uint32_t groups = (s.p.vocab + 7u)/8u;
        const auto threads = MTLSizeMake(256,1,1);
        pass.barrier();
        pass.set_pipeline(s.project);
        pass.bind_buffers({s.a,{x,x_off},s.z});
        pass.set_bytes(s.p,3);
        pass.dispatch(MTLSizeMake(s.p.rank,1,1),threads);
        pass.barrier();
        pass.set_pipeline(s.add);
        pass.bind_buffers({s.b,s.z,{logits,logits_off},s.parts});
        pass.set_bytes(s.p,4);
        pass.dispatch(MTLSizeMake(groups,1,1),threads);
        pass.barrier();
        pass.set_pipeline(s.reduce);
        pass.bind_buffers({s.parts,{argmax,argmax_off}});
        pass.set_bytes(groups,2);
        pass.dispatch(MTLSizeMake(1,1,1),threads);
        pass.barrier();
    }
};

} // namespace q4m
