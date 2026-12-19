#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <crt_externs.h>
#include <dispatch/dispatch.h>
#include <iterator>
#include <limits.h>
#include <mach-o/dyld.h>
#include <memory>
#include <mutex>
#include <string_view>
#include <unistd.h>

namespace q4m {

// Only the standalone local launcher execs mometal with this PID and these
// options. A GUI parent, an inherited PID or a different host opts out.
inline bool ht35_local_deadline_allowed(unsigned width) noexcept {
    auto env = [](const char* key) {
        const char* value = std::getenv(key);
        return std::string_view(value ? value : "");
    };
    const auto workers = env("LUNAMICA_HT35_PROJ_WORKERS");
    if (width < 1 || width > 3 || workers.size() != 1 || workers[0] != char('0' + width) ||
        env("LUNAMICA_HT35").empty() || env("LUNAMICA_LOCAL") != "1" ||
        env("LUNAMICA_HT35_LOCAL_DEADLINE") != "1" || std::getenv("LUNAMICA_APP_PARENT"))
        return false;
    char pid[32];
    const auto id = std::to_chars(std::begin(pid), std::end(pid), ::getpid());
    if (id.ec != std::errc{} || env("LUNAMICA_HT35_LOCAL_DEADLINE_PID") !=
        std::string_view(pid, size_t(id.ptr - pid))) return false;
    char path[PATH_MAX];
    uint32_t len = sizeof(path);
    if (_NSGetExecutablePath(path, &len)) return false;
    const auto* slash = std::strrchr(path, '/');
    if (std::strcmp(slash ? slash + 1 : path, "mometal")) return false;
    const int n = *_NSGetArgc();
    char** args = *_NSGetArgv();
    return n >= 9 && !std::strcmp(args[1], "serve") && !std::strcmp(args[3], "--model-name") &&
           !std::strcmp(args[4], "lunamica-qwen4") && !std::strcmp(args[n-4], "--host") &&
           !std::strcmp(args[n-3], "127.0.0.1") && !std::strcmp(args[n-2], "--port");
}

class Ht35ProjectionDeadline {
    using Clock = std::chrono::steady_clock;
#ifdef HT35_PROJECTION_TEST
    static constexpr auto grace = std::chrono::milliseconds(200);
#else
    static constexpr auto grace = std::chrono::seconds(30);
#endif
    // Immutable after configure. All other fields use the owner's admission
    // mutex, shared with writing[] publication and successful drain.
    bool enabled_ = false;
    bool armed_ = false;
    uint64_t generation_ = 0;
    Clock::time_point end_{};

    template<class State>
    static bool blocked(const State& state) {
        return state.cancelled.load(std::memory_order_acquire) &&
               state.in_flight.load(std::memory_order_acquire) > 0 &&
               std::any_of(std::begin(state.writing), std::end(state.writing), [](bool v) { return v; });
    }

    template<class State>
    void expire_locked(const State& state, uint64_t ticket) const {
        if (enabled_ && armed_ && generation_ == ticket && Clock::now() >= end_ &&
            blocked(state) && ht35_local_deadline_allowed(state.width)) {
            // No logging, destructors, GPU signals or cross-process signals.
            // Hold admission through exit so a new generation cannot race us.
            std::_Exit(124);
        }
    }

public:
    void configure(unsigned width) { enabled_ = ht35_local_deadline_allowed(width); }

    template<class State>
    void cancel(const std::shared_ptr<State>& state) {
        state->cancelled.store(true, std::memory_order_release);
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(state->admission);
        if (armed_ || !blocked(*state)) return;
        armed_ = true;
        const auto ticket = ++generation_;
        end_ = Clock::now() + grace;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(grace).count();
        std::weak_ptr<State> weak = state;
        // Independent of both the blocked worker and the thread waiting on Metal.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ns),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            if (auto current = weak.lock()) {
                std::lock_guard<std::mutex> guard(current->admission);
                current->deadline.expire_locked(*current, ticket);
            }
        });
    }

    // Called under admission after the drain loop. Also cover expiry if the
    // system dispatches the timer late. A drained batch invalidates its ticket.
    template<class State>
    void finish_locked(State& state) {
        if (!state.in_flight.load(std::memory_order_acquire)) {
            armed_ = false;
            state.batch_failed.store(false);
            state.cancelled.store(false, std::memory_order_release);
        } else {
            expire_locked(state, generation_);
        }
    }
};

} // namespace q4m
