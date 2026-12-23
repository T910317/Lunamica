// Multi-threaded stress of the night-handoff protocol, compiled from the
// scheduler source text itself: build.sh extracts NightShortWait, NightTurn and
// night_handoff() verbatim from src/server/server.cpp into extracted_scheduler.inc
// and wait_for_inference() from src/server/server_state.hpp into
// extracted_wait.inc. Only ServerState's unrelated members, the model, the
// socket probe and the environment are replaced by stubs.
//
// It does NOT run a model. It checks the locking protocol only:
//   * the "model" is never entered by two threads at once, and never by a guest
//     while the owner believes it has the lock back
//   * at most one guest runs per invitation
//   * every waiter counter returns to zero, no invitation stays open
//   * every thread finishes (a watchdog aborts on a stall => deadlock / lost wakeup)
#include "short_handoff.hpp"
#include "timed_order.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mi {
using SteadyClock = std::chrono::steady_clock;
using namespace server_detail;

static std::set<std::string> g_flags;
bool g_slow = false;
static bool night_enabled(const char* key) { return g_flags.count(key) != 0; }

// Socket probe stub: one flag per fake fd.
static std::atomic<bool> g_gone[4096];
static bool is_client_disconnected(int fd, bool = false) {
    return fd < 0 || g_gone[fd % 4096].load(std::memory_order_relaxed);
}

struct FakeModel {
    std::atomic<bool> retired{false};
    bool reload_required() const noexcept { return retired.load(std::memory_order_acquire); }
};

struct ServerState {
    FakeModel model;
#ifdef DEVELOP_LOCK
    std::mutex infer_mtx;
    using InferenceLock = std::unique_lock<std::mutex>;
#else
    std::timed_mutex infer_mtx;
    using InferenceLock = std::unique_lock<std::timed_mutex>;
#endif
#include "extracted_wait.inc"
    std::atomic<int> night_short_waiting{0};
    std::atomic<int> night_priority_waiting{0};
    std::atomic<int> night_timed_waiting{0};
    TimedOrder night_timed_order;
    uint64_t night_timed_through = 0;
    uint64_t night_interactive_through = 0;
    std::chrono::steady_clock::time_point night_issued{}, night_deadline{};
    std::condition_variable_any night_cv;
    bool night_invite = false;
    bool night_interactive = false;
    int64_t night_loan_us = 0;
    bool night_done = false;
    std::atomic<int> urgent_requests{0};
};

#include "extracted_scheduler.inc"
} // namespace mi

using namespace mi;

static std::atomic<int> in_model{0};
static std::atomic<long> violations{0};
static std::atomic<long> progress_ticks{0};

struct ModelUse {
    ModelUse() { if (in_model.fetch_add(1) != 0) ++violations; }
    ~ModelUse() { in_model.fetch_sub(1); }
};

static void nap(std::mt19937& r, int max_us) {
    const int us = int(r() % unsigned(max_us + 1));
    if (us) std::this_thread::sleep_for(std::chrono::microseconds(us));
    else std::this_thread::yield();
}

struct Stats {
    std::atomic<long> owners{0}, invitations{0}, served{0}, timeouts{0}, guests{0}, parks{0},
        withdrawn{0}, ordinary{0}, double_guest{0};
};
static Stats S;

// Guards one invitation: how many guests ran while it was open.
static std::atomic<int> guests_this_invite{0};

static void short_request(ServerState& st, unsigned seed, int fd, bool priority, bool resumable, bool allow_timed,
                          bool cancel_early) {
    std::mt19937 r(seed);
    if (cancel_early) g_gone[fd].store(true);
    NightShortWait ticket(st, priority, resumable, allow_timed, fd, false);
    // Now and then a counted waiter is slow to reach the lock, so the owner's
    // invitation times out (2 s) with nobody inside.
    if (g_slow && (r() % 64) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2100 + r() % 400));
    nap(r, 200);
    auto lk = st.wait_for_inference();
    if (!lk.owns_lock()) return;
    NightTurn turn(st, lk, ticket);
    ++progress_ticks;
    if (turn.withdrawn) { ++S.withdrawn; return; }
    if (turn.guest) {
        ++S.guests;
        if (guests_this_invite.fetch_add(1) != 0) ++S.double_guest;
    } else {
        ++S.ordinary;
    }
    {
        ModelUse use;
        nap(r, 300);
    }
    if (turn.interactive && (r() % 2)) {
        // Same order as run_locked: leave the model, park, come back as an ordinary request.
        ++S.parks;
        turn.park(lk);
        ModelUse use;
        nap(r, 200);
    }
}

static void long_request(ServerState& st, unsigned seed, int rounds) {
    std::mt19937 r(seed);
    NightShortWait ticket(st, false, false, false, -1, false);
    auto lk = st.wait_for_inference();
    if (!lk.owns_lock()) return;
    NightTurn turn(st, lk, ticket);
    if (turn.withdrawn) return;
    ++S.owners;
    for (int round = 0; round < rounds; ++round) {
        {
            ModelUse use; // one prefill chunk
            nap(r, 400);
        }
        if (turn.guest) continue; // a guest never hosts
        if (!st.night_short_waiting.load(std::memory_order_acquire)) continue;
        NightShortWait::prune(st);
        const int waiting = st.night_short_waiting.load(std::memory_order_relaxed);
        bool aborted = false;
        const auto start = SteadyClock::now();
        ProgressWindow window{0, 1 << 20};
        const bool sampled = (r() % 2) != 0;
        auto handoff = [&] {
            bool offered = false;
            guests_this_invite.store(0);
            const auto priced = SteadyClock::now();
            const bool done = night_handoff(st, lk, 2000000, priced, 0, 0, window, sampled, 0, offered);
            if (offered) ++S.invitations;
            if (done) ++S.served; else if (offered) ++S.timeouts;
            // We hold infer_mtx again: nobody may be inside the model.
            if (in_model.load() != 0) ++violations;
            if (st.night_invite) ++violations;
            ++progress_ticks;
            return done;
        };
        bounded_handoffs(waiting, aborted, [] { return false; }, handoff, [&] {
            return std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - start).count();
        });
    }
    ModelUse use; // decode
    nap(r, 300);
}

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 20.0;
    const unsigned seed0 = argc > 2 ? unsigned(std::atoi(argv[2])) : 1u;
    // The local launcher's scheduling flags that this extract consults.
    g_flags = {"LUNAMICA_PRUNE_CANCELLED", "LUNAMICA_EARLY_CREDIT", "LUNAMICA_TIMED_TEXT", "LUNAMICA_OLDEST_GUEST"};
    if (argc > 3 && !std::strcmp(argv[3], "plain")) g_flags.clear();
    if (argc > 3 && !std::strcmp(argv[3], "slow")) mi::g_slow = true;

    std::atomic<bool> finished{false};
    std::thread watchdog([&] {
        long last = -1;
        int idle = 0;
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const long now = progress_ticks.load();
            idle = now == last ? idle + 1 : 0;
            last = now;
            // night_handoff waits at most 2 s when nobody accepts; allow a wide margin.
            if (idle >= 30) {
                std::fprintf(stderr, "STALL: no scheduler progress for 30 s (deadlock or lost wakeup)\n");
                std::_Exit(3);
            }
        }
    });

    const auto stop = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    std::mt19937 r(seed0);
    long batches = 0;
    while (std::chrono::steady_clock::now() < stop) {
        ServerState st;
        for (auto& g : g_gone) g.store(false);
        std::vector<std::thread> threads;
        const int owners = 1 + int(r() % 2);
        const int shorts = int(r() % 9);
        for (int i = 0; i < owners; ++i) threads.emplace_back(long_request, std::ref(st), r(), 2 + int(r() % 6));
        for (int i = 0; i < shorts; ++i) {
            const unsigned kind = r() % 3; // 0 priority text, 1 interactive, 2 priority + timed
            threads.emplace_back(short_request, std::ref(st), r(), 16 + i, kind != 1, kind == 1, kind == 2,
                                 (r() % 5) == 0);
        }
        for (auto& t : threads) t.join();
        ++batches;
        ++progress_ticks;
        const bool clean = st.night_short_waiting.load() == 0 && st.night_priority_waiting.load() == 0 &&
            st.night_timed_waiting.load() == 0 && st.urgent_requests.load() == 0 && !st.night_invite &&
            !st.night_done && !st.night_interactive && st.night_timed_through == 0 &&
            st.night_interactive_through == 0 && st.night_loan_us == 0 && in_model.load() == 0;
        if (!clean) {
            std::fprintf(stderr, "LEAK after batch %ld: short=%d priority=%d timed=%d urgent=%d invite=%d done=%d\n",
                         batches, st.night_short_waiting.load(), st.night_priority_waiting.load(),
                         st.night_timed_waiting.load(), st.urgent_requests.load(), int(st.night_invite),
                         int(st.night_done));
            ++violations;
            break;
        }
    }
    finished.store(true);
    watchdog.join();
    std::printf("batches=%ld owners=%ld invitations=%ld served=%ld timeouts=%ld guests=%ld parks=%ld "
                "ordinary=%ld withdrawn=%ld double_guest=%ld violations=%ld\n",
                batches, S.owners.load(), S.invitations.load(), S.served.load(), S.timeouts.load(),
                S.guests.load(), S.parks.load(), S.ordinary.load(), S.withdrawn.load(), S.double_guest.load(),
                violations.load());
    return (violations.load() || S.double_guest.load()) ? 1 : 0;
}
