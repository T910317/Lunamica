// Who gets a std::timed_mutex when some threads wait with lock() and others poll with try_lock_for()?
//
// The server's model lock is a std::timed_mutex. Requests first wait for it in a loop of
// try_lock_for(500 ms). A request that meets an open invitation is sent back and from then on waits
// with lock(), because std::condition_variable_any re-locks that way. This program measures only the
// mutex: no server code is involved.
//
//   lock_order <seconds> <hold-ms> <lock()-threads> <try_lock_for-threads> <try-timeout-ms>
//
// Built with -DTURN_MUTEX and -I src/server (of a checkout that has turn_mutex.hpp), the same threads use the
// arrival-ordered TurnMutex instead: lock(ticket) and lock_unless(ticket, ..., poll).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#include <unistd.h>

#ifdef TURN_MUTEX
#include "turn_mutex.hpp"
#endif

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: lock_order <seconds> <hold-ms> <lock()-threads> <try_lock_for-threads> <try-timeout-ms>\n");
        return 2;
    }
    const int seconds = std::atoi(argv[1]), hold_ms = std::atoi(argv[2]);
    const int plain = std::atoi(argv[3]), polling = std::atoi(argv[4]), timeout_ms = std::atoi(argv[5]);
#ifdef TURN_MUTEX
    mi::server_detail::TurnMutex mutex;
#else
    std::timed_mutex mutex;
#endif
    std::atomic<bool> stop{false};
    std::vector<std::vector<double>> waits(static_cast<size_t>(plain + polling));
    std::vector<std::thread> threads;
    const auto begin = Clock::now();
    for (int i = 0; i < plain + polling; ++i)
        threads.emplace_back([&, i] {
            while (!stop.load()) {
                const auto from = Clock::now();
#ifdef TURN_MUTEX
                const auto ticket = mutex.arrive();
                if (i < plain) {
                    mutex.lock(ticket);
                } else {
                    mutex.lock_unless(ticket, [] { return false; }, std::chrono::milliseconds(timeout_ms));
                }
#else
                if (i < plain) {
                    mutex.lock();
                } else {
                    while (!mutex.try_lock_for(std::chrono::milliseconds(timeout_ms))) {}
                }
#endif
                waits[static_cast<size_t>(i)].push_back(std::chrono::duration<double>(Clock::now() - from).count());
                ::usleep(static_cast<useconds_t>(hold_ms) * 1000);
                mutex.unlock();
                ::usleep(5000);
            }
        });
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    stop.store(true);
    for (auto& thread : threads) thread.join();
    const double ran = std::chrono::duration<double>(Clock::now() - begin).count();

    const auto report = [&](const char* name, int first, int count) {
        if (!count) return;
        std::vector<double> all;
        size_t fewest = SIZE_MAX, most = 0;
        for (int i = first; i < first + count; ++i) {
            const auto& w = waits[static_cast<size_t>(i)];
            all.insert(all.end(), w.begin(), w.end());
            fewest = std::min(fewest, w.size());
            most = std::max(most, w.size());
        }
        std::sort(all.begin(), all.end());
        const auto at = [&](double p) { return all.empty() ? 0.0 : all[std::min(all.size() - 1, static_cast<size_t>(p * all.size()))]; };
        std::printf("  %-22s threads=%d turns=%zu (per thread %zu to %zu) wait: median=%.2f s p90=%.2f s max=%.2f s\n",
                    name, count, all.size(), fewest, most, at(0.5), at(0.9), all.empty() ? 0.0 : all.back());
    };
#ifdef TURN_MUTEX
    std::printf("TurnMutex, %d s, each turn holds the lock %d ms, poll interval %d ms (ran %.1f s)\n", seconds, hold_ms, timeout_ms, ran);
    report("lock(ticket)", 0, plain);
    report("lock_unless(ticket)", plain, polling);
#else
    std::printf("%d s, each turn holds the lock %d ms, try_lock_for timeout %d ms (ran %.1f s)\n", seconds, hold_ms, timeout_ms, ran);
    report("lock()", 0, plain);
    report("try_lock_for() loop", plain, polling);
#endif
    return 0;
}
