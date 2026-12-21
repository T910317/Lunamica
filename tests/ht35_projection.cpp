// No Metal, model or server. The Python driver runs only disposable child processes.
#include "ht35_projection_deadline.hpp"
#include "ane_prefill_watch.hpp"

#include <string>
#include <thread>

using namespace std::chrono_literals;

struct State {
    unsigned width = 1;
    q4m::Ht35ProjectionDeadline deadline;
    std::atomic<bool> cancelled{false}, batch_failed{false};
    std::atomic<int> in_flight{1};
    std::mutex admission;
    bool writing[3] = {true, false, false};
};

int main() {
    const std::string test = std::getenv("PROJECTION_CASE") ? std::getenv("PROJECTION_CASE") : "";
    if (test.empty()) return 2;
    if (test.starts_with("watch-")) {
        const auto* preset = std::getenv("LUNAMICA_LOCAL_ANE_PID");
        if (preset && std::string_view(preset) == "self")
            setenv("LUNAMICA_LOCAL_ANE_PID", std::to_string(getpid()).c_str(), 1);
        auto retired = std::make_shared<std::atomic<bool>>(false);
        if (test == "watch-unwind") {
            setenv("TEST_PREFILL_DELAY_TIMER", "1", 1);
            try {
                q4m::AnePrefillWatch watch(retired);
                std::this_thread::sleep_for(220ms);
                throw 1;
            } catch (int) {
                return retired->load() ? 0 : 15;
            }
        }
        if (test == "watch-late") unsetenv("LUNAMICA_LOCAL_ANE_PID");
        {
            q4m::AnePrefillWatch watch(retired);
            if (test == "watch-revoked") unsetenv("LUNAMICA_LOCAL_ANE_PID");
            if (test == "watch-late")
                setenv("LUNAMICA_LOCAL_ANE_PID", std::to_string(getpid()).c_str(), 1);
            if (test == "watch-done") {
                if (!watch.complete()) return 11;
            } else if (test != "watch-gone") {
                const auto end = std::chrono::steady_clock::now() + 1s;
                while (!retired->load() && std::chrono::steady_clock::now() < end)
                    std::this_thread::sleep_for(1ms);
                if (!retired->load() || watch.complete()) return 12;
                if (test != "watch-released") {
                    std::this_thread::sleep_for(550ms);
                    return test == "watch-hang" ? 13 : 0;
                }
            }
        }
        std::this_thread::sleep_for(600ms);
        return retired->load() == (test == "watch-released") ? 0 : 14;
    }
    const auto pid = std::getenv("LUNAMICA_HT35_LOCAL_DEADLINE_PID");
    if (pid && std::string_view(pid) == "self")
        setenv("LUNAMICA_HT35_LOCAL_DEADLINE_PID", std::to_string(getpid()).c_str(), 1);
    auto s = std::make_shared<State>();
    if (test == "unbounded") s->width = 0;
    if (test == "no-writer") s->writing[0] = false;
    if (test == "idle") s->in_flight.store(0);
    if (test == "late-enable") unsetenv("LUNAMICA_HT35_LOCAL_DEADLINE");
    const bool allowed = q4m::ht35_local_deadline_allowed(s->width);
    if (allowed != (test != "disabled" && test != "unbounded" && test != "late-enable")) return 3;
    s->deadline.configure(s->width);
    if (test == "late-enable") setenv("LUNAMICA_HT35_LOCAL_DEADLINE", "1", 1);
    if (test == "active") {
        std::this_thread::sleep_for(300ms);
        return 0;
    }
    s->deadline.cancel(s);
    if (!s->cancelled.load()) return 4;
    if (test == "hang") {
        // Repeated cancellation cannot keep postponing the same generation.
        for (int i=0; i<12; ++i) {
            std::this_thread::sleep_for(50ms);
            s->deadline.cancel(s);
        }
        return 5;
    }
    if (test == "revoked") unsetenv("LUNAMICA_HT35_LOCAL_DEADLINE");
    if (test == "gone") s.reset();
    if (test == "published") {
        std::lock_guard<std::mutex> lk(s->admission);
        s->writing[0] = false;
    }
    if (test == "reuse" || test == "again") {
        // Retire cancellation A, then hold a new writer across A's old timeout.
        std::this_thread::sleep_for(120ms);
        {
            std::lock_guard<std::mutex> lk(s->admission);
            s->writing[0] = false;
            s->in_flight.store(0);
            s->deadline.finish_locked(*s);
            if (s->cancelled.load()) return 6;
            s->in_flight.store(1);
            s->writing[2] = true;
        }
        if (test == "again") s->deadline.cancel(s);
        std::this_thread::sleep_for(130ms);
        {
            std::lock_guard<std::mutex> lk(s->admission);
            s->writing[2] = false;
            s->in_flight.store(0);
            s->deadline.finish_locked(*s);
        }
    }
    std::this_thread::sleep_for(300ms);
    return 0;
}
