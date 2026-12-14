#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <stdexcept>

namespace mi::server_detail {

// Only wrap counter publication and the first queue sample. A ticket holder
// releases this mutex before attempting infer_mtx. Never wait for a model here.
class TimedOrder {
    std::mutex gate;
    uint64_t next = 0;
    // The connection thread keeps fd open until its ticket is retired.
    // No request pointer is shared. Only probe under gate, without blocking.
    struct Watch { int fd; bool detect_fin, interactive; };
    std::unordered_map<uint64_t, Watch> watchers;

public:
    template<class Publish>
    uint64_t publish(Publish counters, int fd = -1, bool detect_fin = false, bool interactive = false) {
        std::lock_guard<std::mutex> lock(gate);
        if (next == UINT64_MAX) throw std::overflow_error("priority ticket overflow");
        const auto serial = ++next;
        if (fd >= 0) watchers.emplace(serial, Watch{fd, detect_fin, interactive});
        counters();
        return serial;
    }

    // Called by the prefill owner with infer_mtx held, after pruning.
    // Zero retains the ordinary class-only offer. Restrict the candidate
    // set only if every waiter has a live interactive ticket.
    // A nonzero cutoff is a metered advance. Even the last remaining
    // waiter must be watched and must have existed before this round.
    uint64_t oldest_interactive(const std::atomic<int>& waiting, const std::atomic<int>& priority,
                                uint64_t cutoff = 0) {
        std::lock_guard<std::mutex> lock(gate);
        const int n = waiting.load(std::memory_order_acquire);
        if (n < (cutoff ? 1 : 2) || n > 8 || watchers.size() != static_cast<size_t>(n) ||
            priority.load(std::memory_order_acquire)) return 0;
        uint64_t oldest = UINT64_MAX;
        for (const auto& entry : watchers) {
            if (!entry.second.interactive) return 0;
            if (entry.first < oldest) oldest = entry.first;
        }
        return cutoff && oldest > cutoff ? 0 : oldest;
    }

    bool watching(uint64_t serial) {
        std::lock_guard<std::mutex> lock(gate);
        return watchers.count(serial) != 0;
    }

    bool forget(uint64_t serial) {
        std::lock_guard<std::mutex> lock(gate);
        return watchers.erase(serial) != 0;
    }

    // Sweeping and retiring compete for the same entry. Only the winner
    // decrements counters. A later connection can reuse the fd, never the ID.
    template<class Gone, class Retire>
    int sweep(Gone gone, Retire retire) {
        std::lock_guard<std::mutex> lock(gate);
        int removed = 0;
        for (auto it = watchers.begin(); it != watchers.end();) {
            const auto& w = it->second;
            if (!gone(w.fd, w.detect_fin)) {
                ++it;
                continue;
            }
            retire(w.interactive);
            it = watchers.erase(it);
            ++removed;
        }
        return removed;
    }

    template<class Snapshot>
    auto sample(Snapshot counters) {
        std::lock_guard<std::mutex> lock(gate);
        return counters(next);
    }
};

} // namespace mi::server_detail
