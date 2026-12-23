// beta1 only. Shows which waiters learn about reload_required when the thread
// that holds infer_mtx never comes back (the case the 120 s ANE watchdog retires).
// Uses the same verbatim extracts as handoff_stress.cpp (see build.sh).
//
//   new request            -> ServerState::wait_for_inference(): polls the flag, gives up
//   parked interactive guest, and a request that queued during an invitation
//                          -> condition_variable_any::wait() re-locks infer_mtx with a
//                             plain lock(): never sees the flag
//
// Exit 0: behaviour as described (new request released, the other two still blocked).
// Exit 2: both waiters were released too (the gap is closed).
#include "short_handoff.hpp"
#include "timed_order.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace mi {
using SteadyClock = std::chrono::steady_clock;
using namespace server_detail;
static bool night_enabled(const char*) { return false; }
static bool is_client_disconnected(int fd, bool = false) { return fd < 0; }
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
using namespace std::chrono_literals;

int main() {
#ifdef DEVELOP_LOCK
    std::printf("not applicable: this tree has no reload_required / wait_for_inference()\n");
    return 0;
#else
    static ServerState st;
    static std::atomic<bool> guest_parked{false}, guest_back{false}, queued_back{false}, fresh_back{false};
    static std::atomic<bool> owner_stuck{false}, queued_waiting{false}, owner_locked{false}, guest_admitted{false};
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    static std::atomic<long> fresh_ms{-1};

    std::thread owner([] {
        NightShortWait ticket(st, false, false, false, -1, false);
        auto lk = st.wait_for_inference();
        NightTurn turn(st, lk, ticket);
        owner_locked.store(true);
        while (!st.night_short_waiting.load()) std::this_thread::sleep_for(1ms);
        ProgressWindow window{0, 1 << 20};
        bool offered = false;
        // One invitation. The guest decodes, then parks; we get the lock back.
        const bool done = night_handoff(st, lk, 2000000, SteadyClock::now(), 0, 0, window, false, 0, offered);
        std::printf("owner: invitation offered=%d done=%d, resuming prefill\n", int(offered), int(done));
        owner_stuck.store(true);
        // The "GPU/ANE call that never returns": infer_mtx stays held for good.
        for (;;) std::this_thread::sleep_for(1h);
    });
    owner.detach();
    while (!owner_locked.load()) std::this_thread::sleep_for(1ms);

    std::thread guest([] {
        // A resumable (interactive) short request.
        NightShortWait ticket(st, false, true, false, -1, false);
        auto lk = st.wait_for_inference();
        NightTurn turn(st, lk, ticket);
        if (!turn.interactive) {
            std::printf("guest: not admitted as interactive, test setup failed\n");
            std::fflush(stdout);
            std::_Exit(4);
        }
        guest_admitted.store(true);
        // A second, ordinary request reaches the lock while the invitation is still open.
        while (!queued_waiting.load()) {
            lk.unlock();
            std::this_thread::sleep_for(1ms);
            lk.lock();
        }
        guest_parked.store(true);
        turn.park(lk); // returns only with infer_mtx held again
        guest_back.store(true);
    });
    guest.detach();

    std::thread queued([] {
        // An ordinary request that takes infer_mtx during the invitation and
        // therefore waits inside NightTurn's constructor.
        while (!guest_admitted.load()) std::this_thread::sleep_for(1ms);
        NightShortWait ticket(st, false, false, false, -1, false);
        auto lk = st.wait_for_inference();
        if (!lk.owns_lock()) { queued_back.store(true); return; }
        queued_waiting.store(true);
        NightTurn turn(st, lk, ticket);
        queued_back.store(true);
    });
    queued.detach();

    while (!owner_stuck.load()) std::this_thread::sleep_for(1ms);
    std::this_thread::sleep_for(200ms);
    std::printf("watchdog: retiring the instance (reload_required = true)\n");
    st.model.retired.store(true);

    std::thread fresh([] {
        const auto t0 = SteadyClock::now();
        auto lk = st.wait_for_inference();
        fresh_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - t0).count());
        fresh_back.store(!lk.owns_lock());
    });
    fresh.detach();

    std::this_thread::sleep_for(5s);
    std::printf("after 5 s:\n");
    std::printf("  new request      : %s (wait_for_inference returned unlocked after %ld ms -> 503 reload_required)\n",
                fresh_back.load() ? "released" : "BLOCKED", fresh_ms.load());
    std::printf("  parked guest     : %s\n", guest_back.load() ? "released" : "still blocked in NightTurn::park");
    std::printf("  queued in ctor   : %s\n", queued_back.load() ? "released" : "still blocked in NightTurn::NightTurn");
    const bool gap = fresh_back.load() && guest_parked.load() && !guest_back.load() && !queued_back.load();
    std::printf("%s\n", gap ? "RESULT: gap present (two waiters never see reload_required)"
                            : "RESULT: gap not reproduced");
    std::fflush(stdout);
    std::_Exit(gap ? 0 : 2);
#endif
}
