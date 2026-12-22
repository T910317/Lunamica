// Random differential check: C++ reference rules in src/server/short_handoff.hpp
// against the Rust staticlib (crates/policy). Inputs are biased towards the
// boundaries the rules mention and towards integer extremes.
//
// Build (from the repo root):
//   g++ -std=c++20 -O1 -fsanitize=undefined -fno-sanitize-recover=undefined \
//       -Isrc/server tests/protocol/ffi_fuzz.cpp <liblunamica_policy.a> -o ffi_fuzz -lpthread -ldl
// Run:  ./ffi_fuzz [seconds] [seed]
#include "lunamica_policy.h"
#include "short_handoff.hpp" // LUNAMICA_RUST is NOT defined: wrappers call the *_cpp rules

#include <chrono>
#include <cinttypes>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace mi::server_detail;

static std::mt19937_64 rng;

static int64_t pick64() {
    static const int64_t edges[] = {
        INT64_MIN, INT64_MIN + 1, INT64_MAX, INT64_MAX - 1, INT32_MIN, INT32_MAX,
        int64_t(INT32_MAX) + 1, int64_t(INT32_MIN) - 1, UINT32_MAX, -1, 0, 1, 2, 3, 7, 8, 9, 10, 15, 16, 17,
        24, 63, 64, 65, 111, 112, 113, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 767, 768, 769,
        1499, 1500, 1501, 2047, 2048, 2049, 2999, 3000, 3001, 4095, 4096, 4097, 6144, 8191, 8192, 8193,
        32767, 32768, 32769, 65535, 65536, 66047, 66048, 66049, 98815, 98816, 98817, 131072,
        400000, 399999, 400001, 1000000, 1200000, 1199999, 2000000, 2499999, 2500000, 2500001,
        3300000, 3300001, 4100000, 4100001, 4500000, 4500001, 5000000, 5500000, 9500000};
    switch (rng() % 8) {
        case 0: case 1: case 2: {
            int64_t e = edges[rng() % (sizeof(edges) / sizeof(edges[0]))];
            int64_t d = int64_t(rng() % 5) - 2;
            // Avoid UB when nudging an extreme.
            if ((d > 0 && e > INT64_MAX - d) || (d < 0 && e < INT64_MIN - d)) return e;
            return e + d;
        }
        case 3: return int64_t(rng() % 20) - 2;
        case 4: return int64_t(rng() % 200000);
        case 5: return int64_t(rng() % 12000000);
        case 6: return int64_t(rng());
        default: return int64_t(rng() % 2 ? rng() >> (rng() % 64) : -(rng() >> (1 + rng() % 63)));
    }
}
static int32_t pick32() {
    const int64_t v = pick64();
    if (v > INT32_MAX) return rng() % 2 ? INT32_MAX : int32_t(v % INT32_MAX);
    if (v < INT32_MIN) return rng() % 2 ? INT32_MIN : int32_t(-(-(v + 1) % INT32_MAX));
    return int32_t(v);
}
static uint64_t picku64() { return uint64_t(pick64()); }
static uint8_t pick8() {
    switch (rng() % 6) { case 0: return 0; case 1: case 2: return 1; case 3: return 2; case 4: return 255; default: return uint8_t(rng()); }
}

static uint64_t cases = 0, mismatches = 0;
#define CHECK(name, cpp, rust, fmt, ...)                                              \
    do {                                                                              \
        ++cases;                                                                      \
        const int64_t a_ = int64_t(cpp), b_ = int64_t(rust);                          \
        if (a_ != b_) {                                                               \
            if (++mismatches <= 40)                                                   \
                std::printf("MISMATCH %s cpp=%" PRId64 " rust=%" PRId64 " args: " fmt "\n", name, a_, b_, __VA_ARGS__); \
        }                                                                             \
    } while (0)

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 30.0;
    const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20261222ull;
    rng.seed(seed);
    const auto stop = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < stop) {
        for (int it = 0; it < 4096; ++it) {
            const uint8_t a8 = pick8(), b8 = pick8(), c8 = pick8(), d8 = pick8(), e8 = pick8(), f8 = pick8();
            const int32_t a = pick32(), b = pick32(), c = pick32(), d = pick32(), e = pick32(), f = pick32();
            const int64_t x = pick64(), y = pick64();
            const uint64_t u = picku64();
            CHECK("interactive", interactive_cpp(a8, u, x), luna_interactive_v1(a8, u, x), "%u %" PRIu64 " %" PRId64, a8, u, x);
            CHECK("tool_turn", tool_turn_cpp(a8, b8, u, x), luna_tool_turn_v1(a8, b8, u, x), "%u %u %" PRIu64 " %" PRId64, a8, b8, u, x);
            CHECK("auto_guest", auto_guest_cpp(a8, b8, c8, d8, u, x), luna_auto_guest_v1(a8, b8, c8, d8, u, x),
                  "%u %u %u %u %" PRIu64 " %" PRId64, a8, b8, c8, d8, u, x);
            CHECK("prompt_only", prompt_only_cpp(a8, b8, c8, d8, e8, f8), luna_prompt_only_v1(a8, b8, c8, d8, e8, f8),
                  "%u %u %u %u %u %u", a8, b8, c8, d8, e8, f8);
            CHECK("tool_prefix", tool_prefix_cpp(a8, a, b, c), luna_tool_prefix_v1(a8, a, b, c), "%u %d %d %d", a8, a, b, c);
            CHECK("cold_guest", cold_guest_cpp(a8, a, b, c, d), luna_cold_guest_v1(a8, a, b, c, d), "%u %d %d %d %d", a8, a, b, c, d);
            CHECK("tool_span", tool_span_cpp(a8, a, b, c), luna_tool_span_v1(a8, a, b, c), "%u %d %d %d", a8, a, b, c);
            CHECK("loan_us", loan_us_cpp(a, x), luna_loan_us_v1(a, x), "%d %" PRId64, a, x);
            CHECK("spare_us", spare_us_cpp(a, b, c, x), luna_spare_us_v1(a, b, c, x), "%d %d %d %" PRId64, a, b, c, x);
            CHECK("early_us", early_us_cpp(a, b, x, c), luna_early_us_v1(a, b, x, c), "%d %d %" PRId64 " %d", a, b, x, c);
            CHECK("backlog_us", backlog_us_cpp(a, b, x, c), luna_backlog_us_v1(a, b, x, c), "%d %d %" PRId64 " %d", a, b, x, c);
            CHECK("last_us", last_us_cpp(a, b, x, c), luna_last_us_v1(a, b, x, c), "%d %d %" PRId64 " %d", a, b, x, c);
            CHECK("timed_text", timed_text_cpp(a, b, c, d, e, f), luna_timed_text_v1(a, b, c, d, e, f),
                  "%d %d %d %d %d %d", a, b, c, d, e, f);
            CHECK("progress_us", progress_us_cpp(a, b, x, a8), luna_progress_us_v1(a, b, x, a8), "%d %d %" PRId64 " %u", a, b, x, a8);
            CHECK("advance_us", advance_us_cpp(a, b, c, x, a8), luna_advance_us_v1(a, b, c, x, a8), "%d %d %d %" PRId64 " %u", a, b, c, x, a8);
            CHECK("burst_us", burst_us_cpp(a, b, x, a8, c), luna_burst_us_v1(a, b, x, a8, c), "%d %d %" PRId64 " %u %d", a, b, x, a8, c);
            CHECK("park_v2", park_cpp(a8, a, x, y), luna_park_v2(a8, a, x, y), "%u %d %" PRId64 " %" PRId64, a8, a, x, y);
            CHECK("short3", short3_budget_cpp(a), luna_short3_v1(a), "%d", a);
            CHECK("recheck", recheck_cpp(a, b, c, d, e), luna_recheck_v1(a, b, c, d, e), "%d %d %d %d %d", a, b, c, d, e);
            CHECK("recheck8", recheck8_cpp(a, b, c, d, e), luna_recheck8_v1(a, b, c, d, e), "%d %d %d %d %d", a, b, c, d, e);
            CHECK("admit8", admit8_cpp(a, x), luna_admit8_v1(a, x), "%d %" PRId64, a, x);
            CHECK("extra_short", extra_short_cpp(a, b, x), luna_extra_short_v1(a, b, x), "%d %d %" PRId64, a, b, x);
            CHECK("drain", drain_cpp(a8, a, b, c, d, x), luna_drain_v1(a8, a, b, c, d, x), "%u %d %d %d %d %" PRId64, a8, a, b, c, d, x);
            // No C++ reference in the header for these: only require that they return
            // without trapping (a debug build aborts on arithmetic overflow).
            (void)luna_short_v1(a8, u, x);
            (void)luna_first_v1(a8, a, b, x, c);
            (void)luna_second_v1(a, b, c);
            (void)luna_bypass_v1(a8, a, b, c, d, e, x);
            (void)luna_park_v1(a8, a, x);
            (void)luna_disk_v1(a8, u, picku64(), picku64(), picku64(), picku64(), picku64(), picku64(), picku64(),
                               uint32_t(rng()), picku64(), picku64(), picku64());
        }
    }
    std::printf("seed=%" PRIu64 " differential cases=%" PRIu64 " mismatches=%" PRIu64 "\n", seed, cases, mismatches);
    return mismatches ? 1 : 0;
}
