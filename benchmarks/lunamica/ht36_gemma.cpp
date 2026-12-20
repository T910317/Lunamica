// Isolated JSON-lines runner for same-input, single-stream comparisons.
// Reads local files only. No extra stops, sampling, prefix reuse or tools.
#include "gemma4/gemma4.hpp"
#include "json.hpp"
#include "output_fsm.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using mi::Json;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
void check(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }

Json run(const Json& r, mi::Model& model, const mi::Tokenizer& tok) {
    const auto& info = model.info();
    const auto& eos = info.eos_token_ids;
    const auto cap = r["max_tokens"].as_int();
    check(r["max_tokens"].is_int() && cap > 0 && cap <= info.max_seq_len, "invalid output budget");
    check(r["ids"].is_array() != r["messages"].is_array(), "supply ids or messages");
    const auto start = Clock::now();
    model.reset();
    check(model.position() == 0, "cache was not reset");
    std::vector<int> input, output;
    if (r["ids"].is_array()) {
        for (const auto& id : r["ids"].as_array()) {
            check(id.is_int() && id.as_int() >= 0 && id.as_int() < info.vocab_size, "invalid ID");
            input.push_back(int(id.as_int()));
        }
    } else {
        std::vector<mi::ChatMessage> history;
        for (const auto& m : r["messages"].as_array()) {
            check(m["role"].is_string() && m["content"].is_string() && m.as_object().size() == 2,
                  "expected role and text only");
            mi::ChatMessage msg{};
            msg.role = m["role"].as_string();
            msg.content = m["content"].as_string();
            history.push_back(std::move(msg));
        }
        input = tok.encode_chat_template(history, true, "none");
    }
    check(!input.empty() && input.size() <= size_t(info.max_seq_len - cap), "invalid input length");
    const auto encoded = seconds(start);
    Json::Array times;
    Json::Object row;
    int id = -1;
    mi::StepStats stats;
    const auto* logits = model.forward(input.data(), int(input.size()), &id, &stats);
    check(logits && stats.tokens_processed == int(input.size()), "partial prefill");
    std::string buffer, visible;
    bool stopped = false;
    for (int i = 0; i < cap; ++i) {
        if (i) id = model.forward_greedy(id, &stats);
        times.emplace_back(seconds(start));
        check(id >= 0 && id < info.vocab_size, "invalid prediction");
        output.push_back(id);
        stopped = std::find(eos.begin(), eos.end(), id) != eos.end();
        if (stopped) break;
        if (visible.empty()) {
            buffer += tok.decode_token(id, true);
            mi::text::drain_valid_utf8(buffer, visible, false);
            if (!visible.empty()) row["visible"] = seconds(start);
        }
    }
    row["text"] = mi::text::sanitize_utf8(tok.decode(output, true));
    row["done"] = seconds(start);
    row["encoded"] = encoded;
    row["times"] = std::move(times);
    row["input"] = Json::Array(input.begin(), input.end());
    row["output"] = Json::Array(output.begin(), output.end());
    row["rendered"] = mi::text::sanitize_utf8(tok.decode(input));
    row["stop"] = stopped ? "eos" : "length";
    row["hits"] = 0;
    check(model.position() == int(input.size() + output.size() - 1), "invalid final position");
    return row;
}

void controls(mi::Model& model) {
    const int invalid = model.info().vocab_size;
    auto rejects = [&](const int* input, int n) {
        try { model.forward(input, n); } catch (const std::exception&) { return true; }
        return false;
    };
    check(rejects(&invalid, 1) && rejects(nullptr, 1) && rejects(&invalid, 0), "argument guard failed");
    std::vector<int> ids(2050, 107);
    ids[0] = 2;
    check(rejects(ids.data(), model.info().max_seq_len + 1), "context guard failed");
    int blocks = 0;
    model.set_prefill_cancel_check([&]() { return ++blocks == 2; });
    const float* partial = model.forward(ids.data(), int(ids.size()));
    model.set_prefill_cancel_check({});
    check(!partial && model.was_prefill_cancelled() && !model.position(), "partial request leaked state");
    int a = -1, b = -1;
    const auto* f = model.forward(ids.data(), 3, &a);
    check(f && std::isfinite(f[a]) && !model.was_prefill_cancelled() && !model.rewind_to(1) &&
          model.rewind_to(0), "reset or rewind failed");
    model.forward(ids.data(), 3, &b);
    check(a == b && a >= 0, "recovery failed");
    model.reset();
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2 || (argc == 3 && std::string(argv[2]) == "--controls"), "usage: ht36_gemma MODEL [--controls]");
        const auto t = Clock::now();
        mi::ModelLoadConfig cfg;
        cfg.model_dir = argv[1];
        cfg.max_seq_len = 65536;
        cfg.enable_pld = false;
        cfg.ane_dir = cfg.mtp_path = cfg.dflash_dir = "off";
        cfg.kv_bits_explicit = true;
        cfg.kv_bits = 16;
        auto model = mi::load_gemma4(cfg);
        mi::Tokenizer tok;
        tok.load(cfg.model_dir, model->info().arch);
        check(tok.vocab_size() == model->info().vocab_size, "vocabulary mismatch");
        const auto& eos = model->info().eos_token_ids;
        Json::Object ready;
        ready["ready"] = seconds(t);
        ready["bytes"] = int64_t(model->info().mapped_weight_bytes);
        ready["eos"] = Json::Array(eos.begin(), eos.end());
        std::cout << Json(std::move(ready)).dump() << std::endl;
        if (argc == 3) controls(*model);
        std::string line;
        while (std::getline(std::cin, line)) std::cout << run(mi::parse_json(line), *model, tok).dump() << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
