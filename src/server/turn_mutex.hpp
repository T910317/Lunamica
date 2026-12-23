#pragma once

// The model lock, and an optional version of it that is handed out in arrival order.
//
// std::timed_mutex does not say who gets the lock next. On macOS a thread waiting in lock() can be passed over
// for tens of seconds while other threads poll with try_lock_for(). A request that met an open invitation waited
// exactly that way, because std::condition_variable_any takes the lock back with lock() (issue 44).
//
// A request takes a ticket when it starts waiting and keeps it until it is done. The lock goes to the oldest
// ticket that is waiting, whether that request waits for the first time or comes back from a condition variable.
// Each waiter sleeps on its own condition variable, so the order does not depend on the platform.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

namespace mi::server_detail {

class TurnMutex {
public:
    using Ticket = uint64_t;

    // A place in line. Later calls return larger tickets.
    Ticket arrive() noexcept { return issued_.fetch_add(1, std::memory_order_relaxed) + 1; }

    // Waits until the lock is free and no older ticket is waiting.
    void lock(Ticket ticket) {
        std::unique_lock<std::mutex> guard(mutex_);
        Waiter self;
        const auto place = waiting_.emplace(ticket, &self);
        self.ready.wait(guard, [&] { return !locked_ && waiting_.begin() == place; });
        waiting_.erase(place);
        locked_ = true;
    }

    // Like lock(ticket), but wakes every poll interval to call cancelled() without giving up its place.
    // Returns false, without the lock, once cancelled() returns true. cancelled() runs with the queue locked:
    // keep it cheap and do not touch this mutex from it.
    template <class Cancelled>
    bool lock_unless(Ticket ticket, Cancelled&& cancelled,
                     std::chrono::milliseconds poll = std::chrono::milliseconds(500)) {
        if (cancelled()) return false;
        std::unique_lock<std::mutex> guard(mutex_);
        Waiter self;
        const auto place = waiting_.emplace(ticket, &self);
        const auto my_turn = [&] { return !locked_ && waiting_.begin() == place; };
        while (!my_turn()) {
            self.ready.wait_for(guard, poll);
            if (!my_turn() && cancelled()) {
                const bool was_first = waiting_.begin() == place;
                waiting_.erase(place);
                if (was_first) wake_first();
                return false;
            }
        }
        waiting_.erase(place);
        locked_ = true;
        return true;
    }

    // A caller without a ticket arrives now.
    void lock() { lock(arrive()); }

    // Succeeds only when the lock is free and nobody is waiting for it.
    bool try_lock() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (locked_ || !waiting_.empty()) return false;
        locked_ = true;
        return true;
    }

    void unlock() {
        std::lock_guard<std::mutex> guard(mutex_);
        locked_ = false;
        wake_first();
    }

    // The number of requests in line. For tests and diagnostics.
    size_t waiting() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return waiting_.size();
    }

private:
    struct Waiter {
        std::condition_variable ready;
    };

    // Called with mutex_ held.
    void wake_first() {
        if (!locked_ && !waiting_.empty()) waiting_.begin()->second->ready.notify_one();
    }

    mutable std::mutex mutex_;
    std::multimap<Ticket, Waiter*> waiting_;  // oldest ticket first; a waiter removes itself before it returns
    std::atomic<Ticket> issued_{0};
    bool locked_ = false;
};

// The lock that serializes the model. Arrival order removes the very long waits of issue 44, but most short
// requests then wait longer because they no longer overtake older ones. Which one suits a deployment depends on
// its traffic, so the order is chosen when the server starts and the default stays std::timed_mutex.
class ModelMutex {
public:
    using Ticket = TurnMutex::Ticket;

    explicit ModelMutex(bool arrival_order) : arrival_order_(arrival_order) {}

    bool arrival_order() const noexcept { return arrival_order_; }

    // Without arrival order a ticket has no meaning.
    Ticket arrive() noexcept { return arrival_order_ ? turns_.arrive() : 0; }

    void lock(Ticket ticket) {
        if (arrival_order_) turns_.lock(ticket);
        else timed_.lock();
    }

    // Returns false, without the lock, once cancelled() returns true.
    template <class Cancelled>
    bool lock_unless(Ticket ticket, Cancelled&& cancelled,
                     std::chrono::milliseconds poll = std::chrono::milliseconds(500)) {
        if (arrival_order_) return turns_.lock_unless(ticket, cancelled, poll);
        while (!cancelled()) {
            if (timed_.try_lock_for(poll)) return true;
        }
        return false;
    }

    // A caller without a ticket arrives now.
    void lock() { lock(arrive()); }

    bool try_lock() { return arrival_order_ ? turns_.try_lock() : timed_.try_lock(); }

    void unlock() {
        if (arrival_order_) turns_.unlock();
        else timed_.unlock();
    }

private:
    const bool arrival_order_;
    std::timed_mutex timed_;
    TurnMutex turns_;
};

// Owns a TurnMutex or a ModelMutex the way std::unique_lock does, and remembers the request's ticket. With arrival
// order, a condition variable that releases and re-takes this lock puts the request back in its original place.
template <class Mutex>
class TicketLock {
public:
    using Ticket = typename Mutex::Ticket;

    TicketLock(Mutex& mutex, Ticket ticket) noexcept : mutex_(&mutex), ticket_(ticket) {}
    TicketLock(Mutex& mutex, std::try_to_lock_t) : mutex_(&mutex), ticket_(mutex.arrive()), owns_(mutex.try_lock()) {}
    TicketLock(TicketLock&& other) noexcept : mutex_(other.mutex_), ticket_(other.ticket_), owns_(other.owns_) {
        other.mutex_ = nullptr;
        other.owns_ = false;
    }
    TicketLock(const TicketLock&) = delete;
    TicketLock& operator=(const TicketLock&) = delete;
    TicketLock& operator=(TicketLock&&) = delete;
    ~TicketLock() {
        if (owns_) mutex_->unlock();
    }

    void lock() {
        mutex_->lock(ticket_);
        owns_ = true;
    }
    template <class Cancelled>
    bool lock_unless(Cancelled&& cancelled) {
        owns_ = mutex_->lock_unless(ticket_, cancelled);
        return owns_;
    }
    void unlock() {
        owns_ = false;
        mutex_->unlock();
    }
    bool owns_lock() const noexcept { return owns_; }

private:
    Mutex* mutex_;
    Ticket ticket_;
    bool owns_ = false;
};

using TurnLock = TicketLock<TurnMutex>;

}  // namespace mi::server_detail
