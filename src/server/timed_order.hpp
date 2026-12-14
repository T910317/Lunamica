#pragma once

#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace mi::server_detail {

// Only wrap counter publication and the first queue sample. A ticket holder
// releases this mutex before attempting infer_mtx. Never wait for a model here.
class TimedOrder {
    std::mutex gate;
    uint64_t next = 0;

public:
    template<class Publish>
    uint64_t publish(Publish counters) {
        std::lock_guard<std::mutex> lock(gate);
        if (next == UINT64_MAX) throw std::overflow_error("priority ticket overflow");
        const auto serial = ++next;
        counters();
        return serial;
    }

    template<class Snapshot>
    auto sample(Snapshot counters) {
        std::lock_guard<std::mutex> lock(gate);
        return counters(next);
    }
};

} // namespace mi::server_detail
