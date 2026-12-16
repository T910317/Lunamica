// Differential tests at the C boundary using the historical v8 conditions.
#include "lunamica_policy.h"
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <initializer_list>

int main() {
    int checks = 0;
    auto check = [&](bool match) {
        if (!match) {
            std::cerr << "policy mismatch at case " << checks << '\n';
            std::exit(1);
        }
        ++checks;
    };
    for (int enable : {0, 1})
    for (int n : {0, 512, 513})
    for (int k : {-1, 0, 1, 64, 65})
        check(luna_short_v1(enable, n, k) == (enable && n <= 512 && k > 0 && k <= 64));

    for (int prev : {0, 512, 8192})
    for (int size : {512, 7679, 7680, 8192, 8704, 8705})
    for (int age : {-1, 0, 9999, 10000})
    for (int rows : {0, 1536, 1792, 2048, 2304, 2560, 3072})
    for (int waiting : {0, 1}) {
        bool recent = prev > 0 && std::abs(prev - size) <= 512 && age >= 0 && age < 10000;
        check(luna_first_v1(waiting, prev, size, age, rows) == (waiting || recent ? rows : 0));
    }
    for (int first = 1280; first <= 3328; first += 128)
    for (int end : {6656, 6657, 6912, 7168, 7169, 8286})
    for (int cut : {0, 6655, 6656, 8217, end-1, end}) {
        bool ok = first >= 1536 && first <= 3072 && first%256 == 0 &&
                  end-first > 4096 && cut >= 6656 && cut < end;
        check(luna_second_v1(first, end, cut) == (ok ? 6144-first : 0));
    }
    for (int enabled : {0, 1})
    for (int rounds = 1; rounds <= 32; ++rounds)
    for (int remaining : {31, 32})
    for (int drafted : {7, 8, 10, 12, 20, 40, 64})
    for (int accepted = 0; accepted <= drafted; ++accepted)
    for (int offset : {-1, 0, 1}) {
        int produced = rounds + accepted;
        bool early = rounds == 8;
        int us = produced * (early ? 7500 : 6650) + offset;
        bool want = enabled && remaining >= 32 && rounds%8 == 0 && drafted >= 8 &&
            100*accepted <= (early ? 35 : 40)*drafted &&
            us >= (early ? 7500 : 6650)*produced && 2*produced <= (early ? 3 : 4)*rounds;
        check(luna_bypass_v1(enabled, remaining, rounds, drafted, accepted, produced, us) == want);
    }
    // SSD checkpoint admission: limits first, then reuse * (prefill - read) > write.
    struct Disk {
        uint64_t bytes = 100, cap = 1000, written = 0, budget = 0;
        uint64_t free_bytes = 600, min_free = 500;
        uint32_t reuse = 2;
        uint64_t prefill_us = 900, write_us = 1000, read_us = 300;
    };
    auto check_disk = [&](uint8_t enabled, uint64_t tokens, Disk c) {
        const auto [bytes, cap, written, budget, free_bytes, min_free, reuse, prefill_us, write_us, read_us] = c;
        int want;
        if (enabled != 1) want = 0;
        else if (tokens == 0 || bytes == 0) want = -6;
        else if (tokens < 1024) want = -1;
        else if (cap > 0 && bytes > cap) want = -2;
        // Use subtraction and division so the independent oracle is exact at UINT64_MAX.
        else if (budget > 0 && (written > budget || bytes > budget - written)) want = -3;
        else if (free_bytes < bytes || free_bytes - bytes < min_free) want = -4;
        else {
            const uint64_t gain = prefill_us > read_us ? prefill_us - read_us : 0;
            want = gain != 0 && reuse > write_us / gain ? 1 : -5;
        }
        check(luna_disk_v1(enabled, tokens, 1024, bytes, cap, written, budget, free_bytes,
                           min_free, reuse, prefill_us, write_us, read_us) == want);
    };
    for (int enabled : {0, 1})
    for (uint64_t tokens : {0ull, 1023ull, 1024ull, 65536ull})
    for (uint64_t bytes : {0ull, 100ull, 1001ull})
    for (uint64_t cap : {0ull, 1000ull})
    for (uint64_t written : {0ull, 900ull, 901ull})
    for (uint64_t budget : {0ull, 1000ull})
    for (uint64_t free_bytes : {0ull, 599ull, 600ull})
    for (uint64_t min_free : {0ull, 500ull})
    for (uint32_t reuse : {0u, 1u, 2u, 3u})
    for (uint64_t read_us : {0ull, 300ull, 900ull, 2000ull})
    for (uint64_t write_us : {0ull, 1000ull, 1200ull})
        check_disk(enabled, tokens, {bytes, cap, written, budget, free_bytes, min_free,
                                     reuse, 900, write_us, read_us});
    check_disk(1, 1024, {.written = UINT64_MAX, .budget = UINT64_MAX});
    check_disk(1, 1024, {.written = UINT64_MAX - 100, .budget = UINT64_MAX});
    check_disk(1, 1024, {.free_bytes = UINT64_MAX, .min_free = UINT64_MAX});
    check_disk(1, 1024, {.free_bytes = UINT64_MAX, .min_free = UINT64_MAX - 100});
    check_disk(1, 1024, {.free_bytes = 99, .min_free = 0});
    check_disk(1, 1024, {.free_bytes = 100, .min_free = 0});
    check_disk(1, 1024, {.reuse = UINT32_MAX, .prefill_us = UINT64_MAX, .write_us = UINT64_MAX, .read_us = 0});
    check_disk(1, 1024, {.reuse = 1, .prefill_us = UINT64_MAX, .write_us = UINT64_MAX, .read_us = 0});
    check_disk(1, UINT64_MAX, {.bytes = UINT64_MAX, .cap = UINT64_MAX, .free_bytes = UINT64_MAX, .min_free = 0});
    std::cout << "C ABI cases passed: " << checks << '\n';
}
