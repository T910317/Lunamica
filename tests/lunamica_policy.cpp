// Differential tests at the C boundary using the historical v8 conditions.
#include "lunamica_policy.h"
#include "short_handoff.hpp"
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

    for (int waiting : {INT32_MIN, -1, 0, 1, 2, 3, 4, INT32_MAX}) {
        const int budget = waiting <= 0 ? 0 : waiting >= 3 ? 3 : waiting;
        check(luna_short3_v1(waiting) == budget);
        check(mi::server_detail::short3_budget_cpp(waiting) == budget);
        for (int cancel_at = 0; cancel_at <= 3; ++cancel_at)
        for (int fail_at = 0; fail_at <= 3; ++fail_at) {
            int attempts = 0, queue = waiting;
            bool aborted = false;
            int served = mi::server_detail::short3_handoffs(queue, aborted,
                [&] { return attempts == cancel_at; },
                [&] {
                    queue = 12; // later arrivals cannot extend the original budget
                    return attempts++ != fail_at;
                });
            int want = std::min({budget, cancel_at, fail_at});
            check(served == want);
            check(aborted == (cancel_at < budget && cancel_at <= fail_at));
            check(attempts == want + (fail_at < budget && fail_at < cancel_at));
        }
    }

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
    std::cout << "C ABI cases passed: " << checks << '\n';
}
