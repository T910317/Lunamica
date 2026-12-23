// Concurrent clients against the real accept loop (mi::run_http_server) with a
// CPU stub in place of the model. Unlike handoff_stress, nothing is extracted:
// the five host sources are compiled as they are, so the HTTP layer, the queue,
// the handoff, the SSE writers and shutdown all run on real threads.
//
// The stub keeps the two promises of the qwen4 backend that the scheduler
// relies on: prefill polls the cancel hook between chunks and reports a partial
// position, and a RAM snapshot restores the longest stored prefix of a prompt.
// It does no arithmetic. Timing, memory pressure and device faults are not
// modelled.
//
// Intended for ThreadSanitizer (build_server_stress.sh <repo> <out> tsan). The
// program itself fails when a request times out, a stream ends without its
// terminal event, a connection is refused while the server is up, or a reply
// has an unexpected status.
//
//   server_stress <seconds> [plain] [shorts=N] [sparse] [control] [port=N]
//     plain    do not export the switches that `lunamica local` sets
//     shorts   number of short interactive clients (default 6; more than 8 keeps a backlog)
//     sparse   keep-warm on, one client of each kind and gaps of seconds, so pings interleave
//     control  add one deliberate data race on the stub. A ThreadSanitizer build
//              must report it; if it does not, a clean run proves nothing.
#include "server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0  // macOS: SIGPIPE is ignored in main() instead
#endif

namespace {

constexpr int kPrefillChunk = 256;        // tokens between two polls of the cancel hook
constexpr int kPrefillChunkMicros = 1500;
constexpr int kDecodeMicros = 400;
// slow=N multiplies the stub's simulated work. macOS sleeps longer than asked for short intervals, so the
// same program is a slower model there. On Linux, slow=N imitates that.
int g_slow = 1;
constexpr int kReplyTimeoutSeconds = 30;

class StubModel final : public mi::Model {
public:
    // Written only by the thread that holds the server's model lock. Read by
    // main() after the server has stopped, and by the control thread on purpose.
    long yields = 0, saves = 0, restores = 0, warm_pings = 0, touched = 0;

    StubModel() {
        info_.arch = "qwen4";
        info_.vocab_size = static_cast<int>(scores_.size());
        info_.max_seq_len = 16384;
        info_.eos_token_ids = {257};
        scores_['A'] = 50;
    }
    const mi::ModelInfo& info() const override { return info_; }
    void reset() override { pos_ = 0; }
    int position() const override { return pos_; }

    const float* forward(const int*, int n, int* best, mi::StepStats*) override {
        cancelled_ = false;
        ++touched;
        if (n == 1) {
            ::usleep(kDecodeMicros * g_slow);
            ++pos_;
        } else {
            for (int done = 0; done < n;) {
                if (done > 0 && cancel_ && cancel_()) {
                    cancelled_ = true;
                    ++yields;
                    break;
                }
                const int step = std::min(kPrefillChunk, n - done);
                ::usleep(kPrefillChunkMicros * g_slow);
                done += step;
                pos_ += step;
            }
        }
        if (best) *best = 'A';
        return scores_.data();
    }
    int forward_greedy(int id, mi::StepStats* stats) override {
        int best = 0;
        forward(&id, 1, &best, stats);
        return best;
    }
    void keep_warm() override {
        ++warm_pings;
        touched += pos_;
    }

    void set_prefill_cancel_check(std::function<bool()> fn) override { cancel_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return cancelled_; }

    bool save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>&, int) override {
        if (pos_ <= 0 || static_cast<int>(tokens.size()) != pos_) return false;
        if (ring_.size() >= 6) ring_.erase(ring_.begin());
        ring_.push_back({tokens, 0});
        ++saves;
        return true;
    }
    bool save_yield_snapshot(const std::vector<int>& tokens, uint64_t& tag) override {
        tag = 0;
        if (!save_ram_snapshot(tokens, {}, 2)) return false;
        tag = ring_.back().tag = next_tag_++;
        return true;
    }
    void finish_yield_snapshot(uint64_t tag) noexcept override {
        if (!tag) return;
        const auto it = std::find_if(ring_.begin(), ring_.end(), [&](const Snapshot& s) { return s.tag == tag; });
        if (it != ring_.end()) ring_.erase(it);
    }
    int restore_best_ram_snapshot(const std::vector<int>& target, std::vector<int>& out,
                                  const std::vector<uint64_t>&, std::vector<uint64_t>* out_images) override {
        if (out_images) out_images->clear();
        if (target.size() <= 1) return 0;
        const Snapshot* best = nullptr;
        for (const auto& s : ring_) {
            if (s.tokens.empty() || s.tokens.size() >= target.size()) continue;
            if (!std::equal(s.tokens.begin(), s.tokens.end(), target.begin())) continue;
            if (!best || s.tokens.size() > best->tokens.size()) best = &s;
        }
        if (!best) return 0;
        out = best->tokens;
        pos_ = static_cast<int>(out.size());
        ++restores;
        return pos_;
    }
    void clear_ram_snapshots() override { ring_.clear(); }

private:
    struct Snapshot {
        std::vector<int> tokens;
        uint64_t tag;
    };
    mi::ModelInfo info_;
    std::array<float, 272> scores_{};
    int pos_ = 0;
    std::function<bool()> cancel_;
    bool cancelled_ = false;
    std::vector<Snapshot> ring_;
    uint64_t next_tag_ = 1;
};

// The byte-level tokenizer fixture of tests/test_v2_invariants.cpp: 256 byte tokens and the chat specials.
void load_byte_tokenizer(mi::Tokenizer& tok, const std::string& dir) {
    auto utf8 = [](std::string& s, uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    };
    auto quoted = [](const std::string& in) {
        std::string out = "\"";
        for (unsigned char c : in) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else out.push_back(static_cast<char>(c));
        }
        return out + "\"";
    };
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    std::string vocab = "{";
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        std::string symbol;
        utf8(symbol, direct[b] ? static_cast<uint32_t>(b) : 256u + extra++);
        if (b) vocab += ",";
        vocab += quoted(symbol) + ":" + std::to_string(b);
    }
    vocab += "}";
    const char* specials[] = {
        "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<|message_system|>", "<|message_user|>", "<|message_model|>",
        "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"};
    std::string added = "[";
    int id = 256;
    for (const char* special : specials) {
        if (id > 256) added += ",";
        added += "{\"id\":" + std::to_string(id++) + ",\"content\":\"" + special + "\",\"special\":true}";
    }
    added += "]";
    const std::string split =
        R"raw((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)raw";
    std::ofstream(dir + "/tokenizer.json", std::ios::binary | std::ios::trunc)
        << "{\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":"
        << quoted(split) << "},\"behavior\":\"Isolated\",\"invert\":false},\"added_tokens\":" << added
        << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab << ",\"merges\":[]}}";
    tok.load(dir, "qwen4");
}

int free_loopback_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    int port = 0;
    if (fd >= 0 && ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0)
        port = ntohs(addr.sin_port);
    if (fd >= 0) ::close(fd);
    return port;
}

int dial(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    timeval timeout{kReplyTimeoutSeconds, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    return fd;
}

const auto kProgramStart = std::chrono::steady_clock::now();
double since_start() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - kProgramStart).count(); }

struct Reply {
    std::string wire;
    bool connected = false, timed_out = false, hung_up = false;
    double began = 0, ended = 0;  // seconds since the program started
};

// One request on a fresh connection. hang_up_after > 0: close once that many body bytes have arrived.
Reply exchange(int port, const char* method, const char* path, const std::string& body, size_t hang_up_after = 0) {
    Reply reply;
    const int fd = dial(port);
    reply.began = reply.ended = since_start();
    if (fd < 0) return reply;
    reply.connected = true;
    std::string request = std::string(method) + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                          "\r\nConnection: close\r\n";
    if (!body.empty())
        request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    request += "\r\n" + body;
    for (size_t sent = 0; sent < request.size();) {
        const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    char buf[8192];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            reply.timed_out = true;
            break;
        }
        if (n <= 0) break;
        reply.wire.append(buf, static_cast<size_t>(n));
        const size_t head = reply.wire.find("\r\n\r\n");
        if (hang_up_after && head != std::string::npos && reply.wire.size() - head - 4 >= hang_up_after) {
            reply.hung_up = true;
            break;
        }
    }
    ::close(fd);
    reply.ended = since_start();
    return reply;
}

// Lower-case filler with a per-client head, so prompts of one client share a prefix, and a random tail.
std::string filler(std::mt19937& rng, size_t len, unsigned client) {
    std::string s(len, ' ');
    for (size_t i = 0; i < len; ++i)
        if (i % 7 != 6) s[i] = static_cast<char>('a' + (client + i * 31u + i / 97u) % 26u);
    if (len > 8) s[len - 2] = static_cast<char>('a' + rng() % 26);
    return s;
}

std::string chat_body(const std::string& content, int max_tokens, bool stream, bool tools) {
    std::string body = R"({"model":"stub","messages":[{"role":"system","content":"You are terse."},{"role":"user","content":")" +
                       content + R"("}],"temperature":0,"reasoning_effort":"none","max_tokens":)" + std::to_string(max_tokens);
    if (tools)
        body += R"(,"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{}}}}],"tool_choice":"auto")";
    if (stream) body += R"(,"stream":true,"stream_options":{"include_usage":true})";
    return body + "}";
}

struct Tally {
    std::mutex mtx;
    std::map<std::string, long> counts;
    std::map<std::string, double> slowest;
    long failures = 0;
    void add(const std::string& key, bool failure, double seconds) {
        std::lock_guard<std::mutex> lock(mtx);
        const std::string full = (failure ? "FAIL  " : "      ") + key;
        ++counts[full];
        slowest[full] = std::max(slowest[full], seconds);
        failures += failure;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const int seconds = argc > 1 ? std::atoi(argv[1]) : 30;
    bool local_switches = true, sparse = false, control = false;
    int shorts = 6, port = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "plain") local_switches = false;
        else if (arg == "sparse") sparse = true;
        else if (arg == "control") control = true;
        else if (arg.rfind("shorts=", 0) == 0) shorts = std::atoi(arg.c_str() + 7);
        else if (arg.rfind("port=", 0) == 0) port = std::atoi(arg.c_str() + 5);
        else if (arg.rfind("slow=", 0) == 0) g_slow = std::max(1, std::atoi(arg.c_str() + 5));
        else {
            std::fprintf(stderr, "usage: server_stress <seconds> [plain] [shorts=N] [sparse] [control] [port=N] [slow=N]\n");
            return 64;
        }
    }
    if (seconds <= 0 || shorts < 0 || shorts > 20) {  // the server admits 32 connections at once
        std::fprintf(stderr, "seconds must be positive and shorts between 0 and 20\n");
        return 64;
    }
    ::signal(SIGPIPE, SIG_IGN);
    if (local_switches) {  // what `lunamica local` exports: crates/cli/src/local.rs with profile V5b
        for (const char* key : {"SHARED", "LATE", "AUTO", "YIELD", "BOTH"})
            ::setenv((std::string("MM_NIGHT_") + key).c_str(), "1", 1);
        for (const char* key : {"REPLAY", "ANCHOR", "FAST", "SECOND"})
            ::setenv((std::string("MM_NIGHT_") + key).c_str(), "0", 1);
        ::setenv("MM_NIGHT_FAST_ROWS", "2304", 1);
        for (const char* key :
             {"LOCAL", "QWEN4_TOOLS", "TOOL_OPEN", "REQUIRE_REPLY_ROOM", "BURST", "CHAT_PREFIX", "COLD_GUEST",
              "EARLY_CREDIT", "EDIT_PREFIX", "EXTRA_SHORT", "FAST_DECODE", "FAST_GDN", "FAST_HC", "FAST_HC_VEC",
              "FAST_HEAD", "FAST_MOE", "HC_TILE", "HOLD_PARKED", "INTERACTIVE", "KV_WINDOW", "LAST_LOAN",
              "LATE_SHORT8", "LONG_QUEUE", "MIXED_DRAIN", "MIXED_SPARE", "MIXED_TILE", "PROGRESS_YIELD",
              "PRUNE_CANCELLED", "Q8_PREFILL", "Q8_REG", "REPEAT_YIELD", "SHORT3", "TIMED_TEXT", "TOOL_PREFIX",
              "TOOL_SPAN", "TOOL_YIELD", "TRANSIENT_YIELD", "YIELD_PING"})
            ::setenv((std::string("LUNAMICA_") + key).c_str(), "1", 1);
    }

    std::string scratch = (std::filesystem::temp_directory_path() / "lunamica-stress-XXXXXX").string();
    if (!::mkdtemp(scratch.data())) {
        std::perror("mkdtemp");
        return 70;
    }
    mi::Tokenizer tok;
    load_byte_tokenizer(tok, scratch);
    std::filesystem::remove_all(scratch);
    if (!port) port = free_loopback_port();

    StubModel stub;
    mi::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = port;
    cfg.model_id = "stub";
    cfg.enable_keep_warm = sparse;
    std::string server_error;
    std::thread server([&] {
        try {
            mi::run_http_server(stub, tok, cfg);
        } catch (const std::exception& e) {
            server_error = e.what();
        }
    });
    for (int tries = 0; tries < 100; ++tries) {  // wait for the listener
        const int fd = dial(port);
        if (fd >= 0) {
            ::close(fd);
            break;
        }
        ::usleep(50 * 1000);
    }

    Tally tally;
    std::atomic<bool> stop{false}, closing{false};
    // While the server runs, every request is answered with 200. Once SIGTERM is raised, a 503, an
    // error event in an open stream, or a closed connection are all acceptable.
    auto record = [&](const std::string& kind, const Reply& reply, bool stream) {
        const bool late = closing.load();
        const std::string phase = late ? "[shutdown] " : "";
        const double took = reply.ended - reply.began;
        if (!reply.connected) {
            if (!late) tally.add(kind + ": connection refused while serving", true, took);
            return;
        }
        if (reply.timed_out) {
            const std::string first = reply.wire.substr(0, std::min(reply.wire.find("\r\n"), size_t{40}));
            std::printf("timeout: %s began at %.1f s and gave up at %.1f s; %zu bytes had arrived (%s)\n", kind.c_str(),
                        reply.began, reply.ended, reply.wire.size(), first.empty() ? "nothing" : first.c_str());
            std::fflush(stdout);
            return tally.add(phase + kind + ": no reply in 30 s", true, took);
        }
        if (reply.wire.empty()) return tally.add(phase + kind + ": closed without a reply", !late, took);
        const std::string status = reply.wire.substr(0, std::min(reply.wire.find("\r\n"), size_t{12}));
        const bool ok = status.find(" 200") != std::string::npos;
        const bool refused_late = late && status.find(" 503") != std::string::npos;
        if (reply.hung_up) return tally.add(phase + kind + ": " + status + ", client hung up", !ok && !refused_late, took);
        if (!ok) return tally.add(phase + kind + ": " + status, !refused_late, took);
        if (!stream) return tally.add(phase + kind + ": " + status, false, took);
        const bool error_event = reply.wire.find("\"error\"") != std::string::npos;
        const bool terminal = reply.wire.find("data: [DONE]") != std::string::npos ||
                              reply.wire.find("event: message_stop") != std::string::npos;
        if (error_event) return tally.add(phase + kind + ": " + status + ", error event", !late, took);
        tally.add(phase + kind + ": " + status + (terminal ? ", complete" : ", stream ended without a terminal event"),
                  !terminal && !late, took);
    };
    // sparse: one client of each kind and gaps of seconds, so the server is idle long enough for keep-warm.
    auto idle = [&](std::mt19937& rng, unsigned jitter_ms) {
        ::usleep(1000 * (rng() % jitter_ms + (sparse ? 1500 + rng() % 2500 : 0)));
    };

    std::vector<std::thread> clients;
    for (unsigned i = 0; i < (sparse ? 1u : 3u); ++i)  // long documents, streamed
        clients.emplace_back([&, i] {
            std::mt19937 rng(100 + i);
            while (!stop.load()) {
                const auto body = chat_body(filler(rng, 2500 + rng() % 9000, i), 24 + static_cast<int>(rng() % 40), true, false);
                record("long chat, stream", exchange(port, "POST", "/v1/chat/completions", body), true);
                if (sparse) idle(rng, 1);
            }
        });
    for (unsigned i = 0; i < static_cast<unsigned>(shorts); ++i)  // short interactive turns, some abandoned mid-stream
        clients.emplace_back([&, i] {
            std::mt19937 rng(200 + i);
            while (!stop.load()) {
                const bool stream = rng() % 2, tools = rng() % 5 == 0;
                const size_t hang_up_after = stream && rng() % 5 == 0 ? 40 + rng() % 200 : 0;
                const auto body = chat_body(filler(rng, 20 + rng() % 300, 7 + i), 4 + static_cast<int>(rng() % 28), stream, tools);
                record(std::string("short chat") + (tools ? " with tool" : "") + (stream ? ", stream" : ""),
                       exchange(port, "POST", "/v1/chat/completions", body, hang_up_after), stream);
                idle(rng, 40);
            }
        });
    for (unsigned i = 0; i < (sparse ? 1u : 2u); ++i)  // Anthropic-style messages
        clients.emplace_back([&, i] {
            std::mt19937 rng(300 + i);
            while (!stop.load()) {
                const bool stream = rng() % 2;
                const std::string body = R"({"model":"stub","max_tokens":)" + std::to_string(6 + rng() % 20) +
                                         R"(,"messages":[{"role":"user","content":")" + filler(rng, 30 + rng() % 600, 20 + i) +
                                         R"("}])" + (stream ? R"(,"stream":true})" : "}");
                record(stream ? "messages, stream" : "messages", exchange(port, "POST", "/v1/messages", body), stream);
                idle(rng, 60);
            }
        });
    clients.emplace_back([&] {  // status endpoints while work is in flight
        std::mt19937 rng(400);
        const std::string body = R"({"model":"stub","messages":[{"role":"user","content":"count me"}]})";
        while (!stop.load()) {
            record("GET /health", exchange(port, "GET", "/health", ""), false);
            record("GET /v1/models", exchange(port, "GET", "/v1/models", ""), false);
            record("count_tokens", exchange(port, "POST", "/v1/messages/count_tokens", body), false);
            ::usleep(1000 * (5 + rng() % 30));
        }
    });
    clients.emplace_back([&] {  // connections that send nothing, or half a request, and leave
        std::mt19937 rng(500);
        const std::string half = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 500\r\n\r\n{\"mess";
        while (!stop.load()) {
            const int fd = dial(port);
            if (fd >= 0) {
                if (rng() % 2) (void)!::send(fd, half.data(), half.size(), MSG_NOSIGNAL);
                ::usleep(1000 * (rng() % 300));
                ::close(fd);
            } else {
                ::usleep(10 * 1000);
            }
        }
    });

    if (control) {
        // Unsynchronised read of a field the server threads write under the model lock.
        long seen = 0;
        std::thread peek([&] {
            for (int i = 0; i < seconds * 100; ++i) {
                seen += stub.touched;
                ::usleep(10 * 1000);
            }
        });
        peek.join();
        std::printf("control: read the stub %d times without the lock (sum %ld); ThreadSanitizer must report it\n",
                    seconds * 100, seen);
    } else {
        std::this_thread::sleep_for(std::chrono::seconds(seconds));
    }
    closing.store(true);
    ::raise(SIGTERM);  // shut down with requests in flight
    const auto raised = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    stop.store(true);
    for (auto& client : clients) client.join();
    server.join();
    const double drain = std::chrono::duration<double>(std::chrono::steady_clock::now() - raised).count();

    long total = 0;
    for (const auto& [key, count] : tally.counts) {
        std::printf("%8ld  %s  (slowest %.1f s)\n", count, key.c_str(), tally.slowest[key]);
        total += count;
    }
    std::printf("%8ld  requests, %s, %d short clients%s, %d s, shutdown took %.1f s\n", total,
                local_switches ? "local switches" : "plain", shorts, sparse ? ", sparse" : "", seconds, drain);
    std::printf("stub: prefill yields=%ld snapshot saves=%ld restores=%ld keep-warm pings=%ld\n", stub.yields, stub.saves,
                stub.restores, stub.warm_pings);
    if (!server_error.empty()) std::printf("server stopped with: %s\n", server_error.c_str());
    const bool passed = tally.failures == 0 && server_error.empty() && total > 0;
    std::printf("%s\n", passed ? "server_stress: PASS" : "server_stress: FAIL");
    return passed ? 0 : 1;
}
