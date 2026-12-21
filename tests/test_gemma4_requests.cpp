// Exercise the production HTTP parser and response writer through an anonymous
// local socket pair. No network listener, model weights or accelerator needed.
#include "core/json.hpp"
#include "models/gemma4/greedy_queue.hpp"
#include "server/http_codec.hpp"
#include "server/server.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
constexpr const char* chat = "/v1/chat/completions";
constexpr const char* plain = R"({"messages":[{"role":"user","content":"Hi"}]})";
constexpr const char* literal = "<think>字</think><tool_call>text</tool_call>";

void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
}

// Production decision boundaries only. Actual async completion, token matching
// and state recovery are exercised by ht36_gemma with MLX.
void greedy_decisions() {
    using namespace mi::gemma4_queue;
    check(use(true, false, false, false, 8191, 2) && prepare(8191, 2, 65536), "last eligible candidate");
    check(!use(true, false, false, false, 8192, 2) && !prepare(8192, 2, 65536), "queue limit");
    check(!prepare(4096, 2, 4096), "model context limit");
    for (int budget : {0, 1}) {
        check(!use(true, false, false, false, 100, budget), "no new work without budget");
        check(use(true, false, false, true, 100, budget) && !prepare(100, budget, 4096), "consume without refill");
    }
    check(!use(false, false, false, true, 100, 2) && !use(true, true, false, true, 100, 2) &&
          !use(true, false, true, true, 100, 2), "disabled, full logits or cancellation callback");
    check(matches(511, 107, 511, 107) && !matches(511, 107, 511, 108) && !matches(511, 107, 512, 107),
          "prediction reuse requires both input and position");
    check(!submit_early(32, true) && submit_early(33, true) && !submit_early(33, false), "delayed submission");
    const std::vector<int> eos{1, 50, 106};
    for (int id : eos) check(!keep(id, eos), "discard at all stop IDs");
    check(keep(107, eos), "retain ordinary prediction");
}

struct Fixture {
    fs::path dir;
    mi::Tokenizer tokenizer;
    mi::ServerConfig cfg;

    Fixture() {
        std::string path = (fs::temp_directory_path() / "gemma4_requests.XXXXXX").string();
        check(::mkdtemp(path.data()) != nullptr, "temporary folder");
        dir = path;
        cfg.model_id = "test";
        cfg.cache_dir = (dir / "cache").string();
        cfg.min_disk_cache_tokens = 1;
        std::ofstream out(dir / "tokenizer.json");
        out << R"({"normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
          "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious"},
          "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
          {"type":"ByteFallback"},{"type":"Fuse"}]},"added_tokens":[{"id":2,"content":"<bos>","special":true},
          {"id":3,"content":"<|turn>","special":true},{"id":4,"content":"<turn|>","special":true}],
          "model":{"type":"BPE","byte_fallback":true,"merges":[],"vocab":{"▁":5,")" << literal << R"(":6)";
        for (unsigned b = 0; b < 256; ++b) {
            char token[7];
            std::snprintf(token, sizeof(token), "<0x%02X>", b);
            out << ",\"" << token << "\":" << 10 + b;
        }
        out << "}}}";
        out.close();
        check(out.good(), "write fixture");
        tokenizer.load(dir.string(), "gemma4");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove(dir / "tokenizer.json", ec);
        fs::remove(dir / "cache", ec);
        fs::remove(dir, ec);
    }
};

struct Stub final : mi::Model {
    mi::ModelInfo meta;
    std::array<float, 266> scores{};
    int pos = 0, starts = 0, calls = 0, snapshots = 0, resets = 0;
    bool cancel_next = false, cancelled = false;
    Stub() {
        meta.arch = "gemma4";
        meta.vocab_size = static_cast<int>(scores.size());
        meta.max_seq_len = 1024;
        meta.eos_token_ids = {1, 4};
    }
    const mi::ModelInfo& info() const override { return meta; }
    int position() const override { return pos; }
    void reset() override { pos = 0; cancelled = false; ++resets; }
    bool was_prefill_cancelled() const override { return cancelled; }
    bool save_ram_snapshot(const std::vector<int>&, const std::vector<uint64_t>&, int) override {
        ++snapshots;
        return false;
    }
    int restore_best_ram_snapshot(const std::vector<int>&, std::vector<int>&, const std::vector<uint64_t>&,
                                  std::vector<uint64_t>*) override {
        ++snapshots;
        return 0;
    }
    const float* forward(const int*, int n, int* best, mi::StepStats*) override {
        ++calls;
        if (!pos) ++starts;
        if (cancel_next) {
            cancel_next = false;
            cancelled = true;
            pos += n / 2;
            return nullptr;
        }
        const int next = pos ? 4 : 6;
        pos += n;
        scores.fill(0);
        scores[next] = 1000;
        if (best) *best = next;
        return scores.data();
    }
    int forward_greedy(int id, mi::StepStats* stats) override {
        int next = 0;
        forward(&id, 1, &next, stats);
        return next;
    }
};

std::string request(std::string body, bool keep = false, const char* route = chat) {
    return std::string("POST ") + route + " HTTP/1.1\r\nHost: localhost\r\nConnection: " +
        (keep ? "keep-alive" : "close") + "\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string exchange_http(Fixture& f, Stub& model, const std::string& input) {
    int fd[2];
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0, "local socket pair");
    std::thread worker([&] { mi::serve_single_http_connection(model, f.tokenizer, f.cfg, fd[0], true); });
    const bool sent = mi::server_detail::send_str(fd[1], input);
    std::string wire;
    bool timed_out = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    char buffer[4096];
    for (;;) {
        auto n = mi::server_detail::recv_some_interruptible(fd[1], buffer, sizeof(buffer), deadline, timed_out);
        if (n <= 0) break;
        wire.append(buffer, static_cast<size_t>(n));
    }
    ::close(fd[1]);
    worker.join();
    check(sent && !timed_out, "local request deadline");
    return wire;
}

void validate(Fixture& f) {
    Stub model;
    auto bad = [&](const std::string& body, const char* route = chat) {
        const auto wire = exchange_http(f, model, request(body, false, route));
        check(wire.starts_with("HTTP/1.1 400") && wire.find("invalid_request_error") != std::string::npos &&
              wire.find("text/event-stream") == std::string::npos, "expected preflight rejection");
        check(!model.calls && !model.resets && !model.snapshots, "rejection touched model");
    };
    for (auto field : {R"("tools":[])", R"("tools":[{}],"tool_choice":"none")", R"("tool_choice":"auto")",
                       R"("functions":[])", R"("parallel_tool_calls":false)", R"("reasoning_effort":"high")",
                       R"("enable_thinking":true)", R"("reasoning":{"effort":"high"})", R"("thinking":true)",
                       R"("chat_template_kwargs":{"enable_thinking":true})", R"("chat_template_kwargs":{"tools":[]})",
                       R"("reasoning_effort":"high","enable_thinking":false)", R"("response_format":{"type":"json_object"})",
                       R"("logprobs":true)", R"("cache_control":{})", R"("lunamica_digits":2)", R"("n":2)",
                       R"("max_tokens":1,"max_completion_tokens":1)", R"("max_tokens":1.5)", R"("temperature":"0")",
                       R"("stream_options":{"unexpected":true})", R"("other_field":true)", R"("stop":[false])",
                       R"("response_format":{"type":"json_schema"})", R"("frequency_penalty":1)"}) {
        bad(std::string(R"({"stream":true,"messages":[{"role":"user","content":"Hi"}],)") + field + "}");
    }
    for (auto part : {R"({"type":"image_url","image_url":{"url":"data:mock"}})", R"({"type":"image"})",
                      R"({"type":"input_audio"})", R"({"type":"tool_result","text":"x"})",
                      R"({"type":"text","text":"x","image_url":"ignored"})", R"({"type":"text","text":"x","cache_control":{}})"}) {
        bad(std::string(R"({"messages":[{"role":"user","content":[)") + part + "]}]}");
    }
    for (auto field : {R"("tool_calls":[])", R"("tool_call_id":"1")", R"("tool_responses":[{}])",
                       R"("function_call":{})", R"("reasoning_content":"hidden")", R"("cache_control":{})"}) {
        bad(std::string(R"({"messages":[{"role":"assistant","content":"Hi",)") + field + "}]}");
    }
    bad(R"({"messages":[{"role":"tool","content":"x"}]})");
    bad(R"({"messages":[{"role":"user","content":null}]})");
    bad(R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f"}}]}]})");
    bad(R"({"messages":[]})");
    for (auto route : {"/v1/messages", "/v1/completions", "/v1/messages/count_tokens", "/v1/prewarm", "/v1/messages/prewarm"})
        bad(plain, route);
    f.cfg.default_effort = "high";
    bad(plain);
    f.cfg.default_effort = "none";
    mi::ChatMessage user{};
    user.role = "user";
    user.content = "Hi";
    model.meta.max_seq_len = static_cast<int>(f.tokenizer.encode_chat_template({user}).size());
    bad(plain); // exact window has no room to generate
    --model.meta.max_seq_len;
    bad(plain);
}

void valid_after_rejection(Fixture& f) {
    Stub model;
    const auto first = request(R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":1})", true);
    const auto bad = request(R"({"stream":true,"messages":[{"role":"tool","content":"x"}]})", true);
    const auto second = request(R"({"model":"test","messages":[{"role":"user","content":"Hi"},
        {"role":"assistant","content":"OK"},{"role":"user","content":[{"type":"text","text":"下一題"}]}],
        "stream":true,"stream_options":{"include_usage":true},"temperature":0,"max_completion_tokens":8,
        "reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":false}})");
    const auto wire = exchange_http(f, model, first + bad + second);
    const size_t fail = wire.find("HTTP/1.1 400");
    const size_t retry = wire.find("HTTP/1.1 200", 1);
    check(wire.starts_with("HTTP/1.1 200") && fail < retry && retry != std::string::npos, "200 -> 400 -> 200");
    check(wire.find(literal) < fail && wire.find(literal, retry) != std::string::npos, "literal text in both replies");
    check(wire.find("text/event-stream", retry) != std::string::npos && wire.ends_with("data: [DONE]\n\n"), "SSE framing");
    check(wire.find("\"cached_tokens\":0", retry) != std::string::npos && wire.find("\"tool_calls\"") == std::string::npos &&
          wire.find("\"reasoning_content\"") == std::string::npos, "only text and no reused tokens");
    check(model.starts == 2 && model.calls == 3 && !model.snapshots && !model.pos, "isolated requests");

    const auto long_text = std::string(R"({"messages":[{"role":"system","content":")") + std::string(160, 's') +
        R"("},{"role":"user","content":")" + std::string(275, 'u') + R"("}]})";
    const auto last = exchange_http(f, model, request(long_text));
    check(last.starts_with("HTTP/1.1 200") && last.find(literal) != std::string::npos, "default chat");
    check(model.starts == 3 && model.calls == 5 && !model.snapshots && !model.pos, "no implicit N-1 or system snapshots");
    model.cancel_next = true;
    const auto cancelled = exchange_http(f, model, request(long_text));
    check(cancelled.empty() && !model.pos && !model.snapshots && !model.cancelled, "discard partially read prompt");
    const auto stopped = exchange_http(f, model, request(
        R"({"messages":[{"role":"user","content":"Hi"}],"reasoning":{"effort":"off"},"stop":"<tool_call>"})"));
    check(stopped.starts_with("HTTP/1.1 200") && stopped.find("<think>字</think>") != std::string::npos &&
          stopped.find("<tool_call>") == std::string::npos && stopped.find("\"cached_tokens\":0") != std::string::npos &&
          model.starts == 5 && !model.pos && !model.snapshots, "fresh request after cancellation, explicit stop");
    check(!fs::exists(f.cfg.cache_dir), "disk cache directory created");
}
} // namespace

int main() {
    try {
        greedy_decisions();
        Fixture f;
        validate(f);
        valid_after_rejection(f);
        std::cout << "Gemma 4 text HTTP checks passed\n";
    } catch (const std::exception& ex) {
        std::cerr << "Gemma 4 HTTP test failed: " << ex.what() << '\n';
        return 1;
    }
}
