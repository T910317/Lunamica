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
    int queued = 0, reused = 0;
    for (int i = 0; i < cap; ++i) {
        if (i) {
            model.set_max_spec_tokens(int(cap) - i);
            id = model.forward_greedy(id, &stats);
            queued += int(stats.greedy_queued);
            reused += int(stats.greedy_reused);
        }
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
    check(model.position() == int(input.size() + output.size() - 1), "invalid final position");
    model.reset(); // include any discarded candidate and its synchronization
    row["done"] = seconds(start);
    row["queued"] = queued;
    row["reused"] = reused;
    row["encoded"] = encoded;
    row["times"] = std::move(times);
    row["input"] = Json::Array(input.begin(), input.end());
    row["output"] = Json::Array(output.begin(), output.end());
    row["rendered"] = mi::text::sanitize_utf8(tok.decode(input));
    row["stop"] = stopped ? "eos" : "length";
    row["hits"] = 0;
    return row;
}

// Replay identical token histories via independent, ordinary forward() calls.
// Compare the full vocabulary after a hit, a miss and an early change of path.
void queue_controls(mi::Model& model) {
    const bool enabled = model.info().quant_desc.find("greedy queue") != std::string::npos;
    int used = 0, queued = 0, admitted = -1;
    std::vector<int> ids(8192);
    for (int i = 0; i < int(ids.size()); ++i) ids[i] = 256 + (i * 7193) % 130007;
    ids[0] = 2;
    const int size = model.info().vocab_size;
    const auto begin = [&](int n) {
        model.reset();
        model.forward(ids.data(), n);
    };
    for (int n : {254, 510, 512, 2047, 8190, 8191}) {
        begin(n);
        mi::StepStats stats{};
        model.set_max_spec_tokens(4);
        const int a = model.forward_greedy(107, &stats);
        const bool scheduled = stats.greedy_queued;
        queued += scheduled;
        if (scheduled && admitted < 0) admitted = n;
        check(!stats.greedy_reused && model.position() == n + 1, "stale candidate");
        if (!enabled || n >= 8191) check(!scheduled, "queue outside its allowed context");
        model.set_max_spec_tokens(3);
        const int b = model.forward_greedy(a, &stats);
        check(stats.greedy_reused == scheduled, "candidate not consumed exactly once");
        used += stats.greedy_reused;
        const int different = (b + 1) % size;
        model.set_max_spec_tokens(2);
        const int c = model.forward_greedy(different, &stats);
        check(!stats.greedy_reused && model.position() == n + 3, "wrong token accepted");
        const int more[] = {c, 1234, 501};
        auto* q = model.forward(more, 3);
        const std::vector<float> values(q, q + size);
        check(model.position() == n + 6, "queue advanced the history");
        begin(n);
        int ref = -1;
        for (auto [input, expected] : {std::pair{107, a}, {a, b}, {different, c}}) {
            model.forward(&input, 1, &ref);
            check(ref == expected, "greedy position mismatch");
        }
        auto* ordinary = model.forward(more, 3);
        check(std::equal(values.begin(), values.end(), ordinary), "KV mismatch after queued steps");
    }
    if (enabled) check(queued >= 2 && queued == used, "controls did not exercise the queue");
    for (int mode = 0; mode < 3; ++mode) {
        const int length = enabled ? admitted : 19;
        begin(length);
        mi::StepStats stats{};
        model.set_max_spec_tokens(8);
        const int pred = model.forward_greedy(107, &stats);
        check(enabled == stats.greedy_queued, "discard test had no candidate");
        if (mode == 0) {
            model.reset();
        } else if (mode == 1) {
            bool rejected = false;
            try { model.forward_greedy(-1); } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected && model.position() == length + 1, "invalid ID changed position");
        } else {
            model.set_prefill_cancel_check([] { return true; });
            check(!model.forward(ids.data(), 2) && model.was_prefill_cancelled(), "failed to cancel prefill");
            model.set_prefill_cancel_check({});
        }
        model.set_max_spec_tokens(1);
        const int answer = model.forward_greedy(pred, &stats);
        check(!stats.greedy_queued && !stats.greedy_reused, "unexpected queue after stop or error");
        model.reset();
        if (mode == 1) {
            begin(length);
            model.forward_greedy(107);
        }
        check(model.forward_greedy(pred) == answer, "recovery diverged from a fresh replay");
    }
    model.reset();
    std::cerr << "queue controls passed, accepted " << used << " of " << queued << " eligible first steps\n";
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
    queue_controls(model);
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
