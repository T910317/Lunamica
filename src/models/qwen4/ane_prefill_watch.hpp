#pragma once

#include "local_ane_process.hpp"

namespace q4m {

// One ticket per pair/triple, never the duration of a document or request.
// Allocation/commit can block even before the usual tail polling begins.
// The async task owns no model, GPU event, raw pointer or submission lock.
class AnePrefillWatch {
    using Clock = std::chrono::steady_clock;
#ifdef HT35_PROJECTION_TEST
    static constexpr auto limit = std::chrono::milliseconds(180);
    static constexpr auto grace = std::chrono::milliseconds(300);
#else
    static constexpr auto limit = std::chrono::seconds(120);
    static constexpr auto grace = std::chrono::seconds(30);
#endif

    static bool disposable() noexcept {
        const auto* mixed = std::getenv("LUNAMICA_MIXED_ANE");
        return mixed && !std::strcmp(mixed, "1") && local_ane_process("LUNAMICA_LOCAL_ANE_PID");
    }

    struct Ticket {
        explicit Ticket(std::shared_ptr<std::atomic<bool>> flag) : retired(std::move(flag)) {}
        const std::shared_ptr<std::atomic<bool>> retired;
        const bool local = disposable();
        const Clock::time_point due = Clock::now() + limit;
        std::mutex mutex;
        bool active = true;
    };
    const std::shared_ptr<Ticket> ticket;

public:
    explicit AnePrefillWatch(const std::shared_ptr<std::atomic<bool>>& retired)
        : ticket(std::make_shared<Ticket>(retired)) {
#ifdef HT35_PROJECTION_TEST
        // Simulate a delayed dispatch callback when unwinding across the deadline.
        if (std::getenv("TEST_PREFILL_DELAY_TIMER")) return;
#endif
        std::weak_ptr<Ticket> weak = ticket;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(limit).count();
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ns),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            auto current = weak.lock();
            if (!current) return;
            std::lock_guard<std::mutex> lock(current->mutex);
            if (!current->active) return;
            current->retired->store(true, std::memory_order_release);
            if (!current->local) return;
            // Only a verified local ANE worker can stop itself. In particular
            // an embedded model must keep its planes alive while GPU work waits.
            const auto delay = std::chrono::duration_cast<std::chrono::nanoseconds>(grace).count();
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay),
                           dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                if (auto stalled = weak.lock()) {
                    std::lock_guard<std::mutex> guard(stalled->mutex);
                    if (stalled->active && disposable()) std::_Exit(125);
                }
            });
        });
    }

    AnePrefillWatch(const AnePrefillWatch&) = delete;
    AnePrefillWatch& operator=(const AnePrefillWatch&) = delete;

    // On timeout keep watching through the caller's unwind and safe drain.
    bool complete() {
        std::lock_guard<std::mutex> lock(ticket->mutex);
        if (Clock::now() >= ticket->due) ticket->retired->store(true, std::memory_order_release);
        if (ticket->retired->load(std::memory_order_acquire)) return false;
        ticket->active = false;
        return true;
    }
    ~AnePrefillWatch() {
        std::lock_guard<std::mutex> lock(ticket->mutex);
        // The timer itself can be delayed. Also cover exceptions that skip complete().
        if (ticket->active && Clock::now() >= ticket->due)
            ticket->retired->store(true, std::memory_order_release);
        ticket->active = false;
    }
};

} // namespace q4m
