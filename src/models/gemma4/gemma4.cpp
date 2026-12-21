// Experimental Gemma 4 E2B text graph. MLX is the tensor runtime, not a model
// server. The catalog verifies the *entire* fixed profile before any payload I/O.
#include "gemma4.hpp"
#include "greedy_queue.hpp"
#include "../../core/model_catalog.hpp"
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <utility>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace mi {
namespace {
namespace mx = mlx::core;
using mx::array;
using Arrays = std::vector<array>;
using Clock = std::chrono::steady_clock;
constexpr int layers = 35;
constexpr int owners = 15;
constexpr int window = 512;
constexpr int chunk = 2048;
constexpr int vocab = 262144;
constexpr int hidden = 1536;
constexpr int per_layer = 256;
constexpr int heads = 8;
constexpr float eps = 1e-6f;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool requested(const std::string& s) {
    return !s.empty() && s != "auto" && s != "off" && s != "none";
}

void check_options(const ModelLoadConfig& cfg) {
    require(cfg.max_seq_len > 0 && cfg.max_seq_len <= 131072, "Gemma 4 E2B context must be in 1..131072");
    require(!cfg.kv_bits_explicit || cfg.kv_bits == 16, "Gemma 4 E2B requires BF16 KV (--kv-bits 16)");
    require(!requested(cfg.ane_dir) && !cfg.ane_rows_explicit && cfg.ane_share_layers == 0 &&
            !requested(cfg.ane_tag), "Gemma 4 E2B does not support ANE placement");
    const char* adapter = std::getenv("LUNAMICA_OUTPUT_PEFT");
    require(!requested(cfg.mtp_path) && !requested(cfg.dflash_dir) && cfg.mtp_depth == 0 &&
            !requested(cfg.loop_dir) && !requested(cfg.edit_path) && !cfg.sparse_kv_budget &&
            !cfg.exact_nvfp4_act && (!adapter || !*adapter),
            "Gemma 4 E2B does not support speculation, adapters, loops or sparse KV");
}

array bf(float x) { return array(x, mx::bfloat16); }

array project(const array& input, const array& weight) {
    return mx::matmul(input, mx::transpose(weight));
}

// Keep the rounded BF16 operations inside the same elementwise graph, including
// the multiplication by the up projection for GeGLU, but not the PLE residual.
array gelu_body(const array& x) {
    const auto t = mx::clip(x, bf(-10), bf(10));
    auto cubic = bf(0.044715f) * mx::power(t, bf(3));
    return bf(0.5f) * x * (bf(1) + mx::tanh(bf(0.7978845608028654f) * (t + cubic)));
}

array geglu(const array& gate, const array& up) {
    static const auto f = mx::compile([](const Arrays& v) -> Arrays {
        return {gelu_body(v[0]) * v[1]};
    }, true);
    return f({gate, up}).front();
}

array gelu(const array& x) {
    static const auto f = mx::compile([](const Arrays& v) -> Arrays { return {gelu_body(v[0])}; }, true);
    return f({x}).front();
}

array cap(const array& x) {
    static const auto f = mx::compile([](const Arrays& v) -> Arrays {
        return {mx::tanh(v[0] / bf(30)) * bf(30)};
    }, true);
    return f({x}).front();
}

array frequencies() {
    // The 128 rotated channels use a 512-wide frequency grid. Setting the
    // other periods to infinity preserves the nontraditional half pairing.
    auto powers = mx::arange(0, 128, 2, mx::float32) / array(512.f);
    return mx::concatenate({mx::power(array(1e6f), powers),
                            mx::full({192}, std::numeric_limits<float>::infinity())}, 0);
}

array rows(const array& a, int begin, int end) {
    return mx::slice(a, {0, 0, begin, 0}, {1, 1, end, a.shape(3)});
}

// A multi-token chunk needs up to window-1 preceding keys, while single
// queries may use a ring in physical order. Never take a slice of a wrapped
// ring as though it were a contiguous history.
struct KV {
    std::optional<array> key, value;
    int cursor = 0;

    // Global attention grows in pages. Slice writes can re-use the old
    // allocation between page boundaries. The unused tail is never attended.
    array extend(const std::optional<array>& old, const array& input) const {
        constexpr int page = 256;
        const int end = cursor + input.shape(2);
        if (old && end <= old->shape(2)) {
            return mx::slice_update(*old, input, {0, 0, cursor, 0}, {1, 1, end, input.shape(3)});
        }
        const int slack = (page - end % page) % page;
        Arrays parts;
        if (old) parts.push_back(rows(*old, 0, cursor));
        parts.push_back(input);
        if (slack) parts.push_back(mx::zeros({1, 1, slack, input.shape(3)}, input.dtype()));
        return parts.size() == 1 ? input : mx::concatenate(parts, 2);
    }

    array visible(const array& data, bool local) const {
        return !local && cursor < data.shape(2) ? rows(data, 0, cursor) : data;
    }

    array append(const std::optional<array>& old, const array& input) const {
        if (!old) return input;
        const int used = old->shape(2);
        if (input.shape(2) == 1 && used >= window) {
            auto ring = used > window ? rows(*old, used - window, used) : *old;
            const int i = cursor >= window ? 0 : cursor;
            return mx::slice_update(ring, input, {0, 0, i, 0}, {1, 1, i + 1, input.shape(3)});
        }
        array prev = *old;
        if (cursor < used) prev = mx::concatenate({rows(prev, cursor, used), rows(prev, 0, cursor)}, 2);
        if (used >= window) prev = rows(prev, used - window + 1, used);
        return mx::concatenate({prev, input}, 2);
    }
    void write(const array& k, const array& v, bool local) {
        if (!local) {
            key = extend(key, k);
            value = extend(value, v);
            cursor += k.shape(2);
            return;
        }
        const bool rotate = k.shape(2) == 1 && key && key->shape(2) >= window;
        key = append(key, k);
        value = append(value, v);
        cursor = rotate ? (cursor >= window ? 1 : cursor + 1) : key->shape(2);
    }
};

struct Mask {
    std::string mode;
    std::optional<array> values;
    Mask(int n, int position, bool local) {
        if (n == 1) return;
        if (!local || n + position <= window) {
            mode = "causal";
            return;
        }
        mode = "array";
        const int tail = std::min(position, window - 1);
        const auto k = mx::arange(tail + n);
        const auto q = mx::reshape(mx::arange(tail, tail + n), {n, 1});
        values = mx::logical_and(q >= k, q < k + array(window));
    }
};

struct Block {
    const std::unordered_map<std::string, array>& weights;
    const std::string prefix;
    const array& w(const std::string& name) const { return weights.at(prefix + name); }
    array norm(const array& x, const std::string& name) const { return mx::fast::rms_norm(x, w(name), eps); }
    array linear(const array& x, const std::string& name) const { return project(x, w(name)); }
};

class Gemma4 final : public Model {
    ModelInfo info_;
    std::unordered_map<std::string, array> weights_;
    using State = std::array<KV, owners>;
    State cache_;
    struct Prepared {
        int input;
        int position;
        int streak;
        array prediction;
        State state;
    };
    std::optional<Prepared> pending_;
    bool pipeline_ = false;
    int remaining_ = 0;

    // Speculative state is private to one serialized model invocation. A
    // consumer may change the next ID or switch to a request for full logits.
    // Invalidate first, then drain the actual result (not a thread's default stream).
    void discard() {
        if (!pending_) return;
        auto winner = std::move(pending_->prediction);
        pending_.reset();
        (void)winner.item<uint32_t>();
    }

    const array periods_ = frequencies();
    std::optional<array> output_;
    std::function<bool()> cancel_;
    int pos_ = 0;
    bool cancelled_ = false;

    void read_weights(const std::string& dir) {
        Arrays active;
        constexpr std::string_view prefix = "language_model.model.";
        for (const auto& file : catalog_shards(dir)) {
            auto shard = mx::load_safetensors(dir + "/" + file).first;
            for (const auto& [name, tensor] : shard) {
                if (!name.starts_with(prefix)) continue;
                std::string key = name.substr(prefix.size());
                // Layers 15..34 have no independent K/V computation.
                if (key.starts_with("layers.") && std::stoi(key.substr(7)) >= owners &&
                    (key.ends_with(".k_proj.weight") || key.ends_with(".k_norm.weight") ||
                     key.ends_with(".v_proj.weight"))) continue;
                require(tensor.dtype() == mx::bfloat16 && weights_.emplace(key, tensor).second,
                        "invalid or duplicate Gemma 4 BF16 weight");
                info_.mapped_weight_bytes += tensor.nbytes();
                active.push_back(tensor);
            }
        }
        require(active.size() == 540, "incomplete Gemma 4 E2B text weights");
        mx::eval(std::move(active));
    }

    array transformer(const array& tokens, int n, bool cache_only, State& state, int offset_value) {
        const auto& emb = weights_.at("embed_tokens.weight");
        auto h = mx::take(emb, tokens, 0) * bf(std::sqrt(float(hidden)));
        const mx::Shape ple_shape{1, n, layers, per_layer};
        auto lookup = mx::take(weights_.at("embed_tokens_per_layer.weight"), tokens, 0) * bf(16);
        auto projection = project(h, weights_.at("per_layer_model_projection.weight")) *
                          bf(1.f / std::sqrt(float(hidden)));
        projection = mx::fast::rms_norm(mx::reshape(projection, ple_shape),
                                        weights_.at("per_layer_projection_norm.weight"), eps);
        const auto extra = (projection + mx::reshape(lookup, ple_shape)) * bf(std::sqrt(0.5f));
        const array offset(offset_value);
        const Mask wide(n, offset_value, false), narrow(n, offset_value, true);
        for (int i = 0; i < layers; ++i) {
            const Block block{weights_, "layers." + std::to_string(i) + "."};
            const bool local = i % 5 != 4;
            const int d = local ? 256 : 512;
            const auto& mask = local ? narrow : wide;
            const auto input = block.norm(h, "input_layernorm.weight");
            const auto qkv = [&](const char* name, int count) {
                return mx::reshape(block.linear(input, name), {1, n, count, d});
            };
            const auto rotate = [&](const array& x) {
                auto heads_first = mx::transpose(x, {0, 2, 1, 3});
                if (local) return mx::fast::rope(heads_first, d, false, 1e4f, 1.f, offset);
                return mx::fast::rope(heads_first, d, false, std::nullopt, 1.f, offset, periods_);
            };
            // Shared layers consume the last matching owner for this exact step.
            KV& kv = state[i < owners ? i : (local ? 13 : 14)];
            if (i < owners) {
                auto k = rotate(block.norm(qkv("self_attn.k_proj.weight", 1), "self_attn.k_norm.weight"));
                auto v = mx::fast::rms_norm(qkv("self_attn.v_proj.weight", 1), std::nullopt, eps);
                kv.write(k, mx::transpose(v, {0, 2, 1, 3}), local);
                // Prefill chunks preceding the last token only need the 15 cache
                // outputs. The last owner's attention and later layers are dead.
                if (cache_only && i == owners - 1) return h;
            }
            auto q = rotate(block.norm(qkv("self_attn.q_proj.weight", heads), "self_attn.q_norm.weight"));
            auto a = mx::fast::scaled_dot_product_attention(q, kv.visible(*kv.key, local),
                kv.visible(*kv.value, local), 1.f, -1, mask.mode, mask.values);
            a = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {1, n, heads * d});
            h = h + block.norm(block.linear(a, "self_attn.o_proj.weight"), "post_attention_layernorm.weight");
            auto x = block.norm(h, "pre_feedforward_layernorm.weight");
            auto act = geglu(block.linear(x, "mlp.gate_proj.weight"), block.linear(x, "mlp.up_proj.weight"));
            h = h + block.norm(block.linear(act, "mlp.down_proj.weight"), "post_feedforward_layernorm.weight");
            auto gate = gelu(block.linear(h, "per_layer_input_gate.weight")) * mx::take(extra, i, 2);
            h = h + block.norm(block.linear(gate, "per_layer_projection.weight"), "post_per_layer_input_norm.weight");
            h = h * block.w("layer_scalar");
        }
        return cap(project(mx::fast::rms_norm(h, weights_.at("norm.weight"), eps), emb));
    }

    // At most one extra greedy step. Only the matching next call may
    // commit its KV. No layer aliases a stale state after a reset or a miss.
    int overlap(int token, int budget, StepStats* stats) {
        const bool matched = pending_ && gemma4_queue::matches(pending_->position, pending_->input, pos_, token);
        const int streak = matched ? pending_->streak + 1 : 1;
        if (!matched) discard();
        State active = matched ? std::move(pending_->state) : cache_;
        auto current = matched ? std::move(pending_->prediction)
                               : mx::argmax(transformer(array(&token, {1, 1}, mx::int32), 1, false, active, pos_));
        pending_.reset();
        if (!matched) mx::async_eval(current);

        const int after = pos_ + 1;
        // Avoid carrying a second long global KV and skip known final steps.
        std::optional<Prepared> candidate;
        if (gemma4_queue::prepare(after, budget, info_.max_seq_len)) {
            State future = active;
            const auto input = mx::reshape(mx::astype(current, mx::int32), {1, 1});
            auto prediction = mx::argmax(transformer(input, 1, false, future, after));
            candidate.emplace(Prepared{-1, after, streak, std::move(prediction), std::move(future)});
        }

        // Short replies can end before the overlapped work pays for a
        // discarded last step. Build the graph while waiting, but keep the
        // GPU submission behind the EOS check until a sustained run of hits.
        const bool early = gemma4_queue::submit_early(streak, candidate.has_value());
        if (early) mx::async_eval(candidate->prediction);
        const int next = int(current.item<uint32_t>());
        require(next >= 0 && next < vocab, "invalid Gemma 4 prediction");
        const auto& eos = info_.eos_token_ids;
        if (candidate && gemma4_queue::keep(next, eos)) {
            candidate->input = next;
            if (!early) mx::async_eval(candidate->prediction);
            pending_ = std::move(candidate);
        } else if (early) {
            (void)candidate->prediction.item<uint32_t>(); // charge unused work to this request
        }
        cache_ = std::move(active);
        pos_ = after;
        if (stats) {
            stats->greedy_queued = early || pending_.has_value();
            stats->greedy_reused = matched;
        }
        return next;
    }

    bool advance(const int* ids, int count, int* next, StepStats* stats, bool read_logits) {
        if (stats) *stats = {};
        const auto start = Clock::now();
        cancelled_ = false;
        const int budget = std::exchange(remaining_, 0);
        if (!ids || count <= 0 || count > info_.max_seq_len - pos_) {
            discard();
            throw std::invalid_argument("invalid Gemma 4 input or context overflow");
        }
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0 || ids[i] >= vocab) {
                discard();
                throw std::invalid_argument("invalid Gemma 4 token ID");
            }
        }
        int i = 0;
        try {
            if (gemma4_queue::use(pipeline_, read_logits, bool(cancel_), pending_.has_value(), pos_ + 1, budget)) {
                *next = overlap(*ids, budget, stats);
                i = count;
            } else {
                discard();
            }
            while (i < count) {
                if (count > 1 && cancel_ && cancel_()) {
                    reset();
                    cancelled_ = true;
                    return false;
                }
                const int remaining = count - i;
                if (remaining > 1) {
                    const int n = std::min(remaining - 1, chunk);
                    transformer(array(ids + i, {1, n}, mx::int32), n, true, cache_, pos_);
                    Arrays state;
                    for (const auto& kv : cache_) {
                        state.push_back(*kv.key);
                        state.push_back(*kv.value);
                    }
                    mx::eval(std::move(state));
                    mx::clear_cache();
                    pos_ += n;
                    i += n;
                } else {
                    auto logits = transformer(array(ids + i, {1, 1}, mx::int32), 1, false, cache_, pos_);
                    if (read_logits) output_ = mx::astype(logits, mx::float32);
                    if (next) {
                        auto winner = mx::argmax(logits);
                        if (read_logits) mx::eval(*output_, winner);
                        *next = int(winner.item<uint32_t>());
                    } else {
                        mx::eval(*output_);
                    }
                    ++pos_;
                    ++i;
                }
            }
        } catch (...) {
            reset(); // discard any partially updated layer state
            throw;
        }
        if (stats) {
            // The existing timing boundary is a synchronous forward operation.
            // This includes host encoding and waiting, not GPU busy counters.
            stats->tokens_processed = count;
            stats->gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        return true;
    }

public:
    explicit Gemma4(const ModelLoadConfig& cfg) {
        const auto start = Clock::now();
        const char* control = std::getenv("LUNAMICA_HT36_GEMMA_PIPELINE");
        pipeline_ = control && std::string_view(control) == "1";
        const auto report = inspect_model_catalog(cfg.model_dir);
        require(report["gemma4_e2b_text_layout"].as_bool(), "requires the Gemma 4 E2B BF16 text layout");
        info_.arch = "gemma4";
        info_.model_dir = cfg.model_dir;
        info_.quant_desc = "E2B BF16 text, MLX GPU (experimental)";
        if (pipeline_) info_.quant_desc += ", single-step greedy queue";
        info_.vocab_size = vocab;
        info_.hidden_size = hidden;
        info_.num_layers = info_.num_visits = layers;
        info_.max_seq_len = cfg.max_seq_len;
        for (const auto& id : report["eos_token_id"].as_array()) {
            require(id.is_int() && id.as_int() >= 0 && id.as_int() < vocab, "invalid Gemma 4 stop ID");
            info_.eos_token_ids.push_back(int(id.as_int()));
        }
        auto eos = info_.eos_token_ids;
        std::sort(eos.begin(), eos.end());
        require(eos == std::vector<int>{1, 50, 106}, "unsupported Gemma 4 stop convention");
        read_weights(cfg.model_dir);
        info_.load_time_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    // One call, one budget. Without an explicit horizon there is no new work.
    void set_max_spec_tokens(int n) override { remaining_ = n; }
    const ModelInfo& info() const override { return info_; }
    int position() const override { return pos_; }
    void reset() override {
        remaining_ = 0;
        discard();
        cache_ = {};
        output_.reset();
        pos_ = 0;
        cancelled_ = false;
    }
    void set_prefill_cancel_check(std::function<bool()> fn) override {
        discard();
        cancel_ = std::move(fn);
    }
    bool was_prefill_cancelled() const override { return cancelled_; }
    const float* forward(const int* ids, int n, int* next, StepStats* stats) override {
        if (!advance(ids, n, next, stats, true)) return nullptr;
        return output_->data<float>();
    }
    int forward_greedy(int token, StepStats* stats) override {
        int next = -1;
        advance(&token, 1, &next, stats, false);
        return next;
    }
};
} // namespace

std::unique_ptr<Model> load_gemma4(const ModelLoadConfig& cfg) {
    check_options(cfg);
    require(mx::metal::is_available(), "Gemma 4 requires MLX Metal support");
    return std::make_unique<Gemma4>(cfg);
}
} // namespace mi
