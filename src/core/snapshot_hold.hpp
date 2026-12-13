#pragma once

#include <cstddef>
#include <cstdint>

namespace mi {

// All operations run under infer_mtx. A parked request owns only a number,
// never a slot pointer. Expiry or a higher-priority replacement is allowed.
struct SnapshotHold {
    uint64_t generation = 0;
    uint32_t readers = 0;
};

template<class Ring>
uint64_t hold_latest(Ring& ring, uint64_t seq) noexcept {
    if (!seq) return 0;
    for (auto& slot : ring) {
        if (!slot.valid || slot.last_used_seq != seq) continue;
        auto& hold = slot.hold;
        if (hold.readers == UINT32_MAX) return 0;
        if (!hold.readers) hold.generation = seq;
        ++hold.readers;
        return hold.generation;
    }
    return 0;
}

template<class Ring>
void release_hold(Ring& ring, uint64_t generation) noexcept {
    for (auto& slot : ring) {
        auto& hold = slot.hold;
        if (hold.readers && hold.generation == generation) {
            if (!--hold.readers) hold.generation = 0;
            return;
        }
    }
}

// Do not sacrifice a branch checkpoint to save a regular chat prefix.
// If all replaceable slots are in use, decline this optional save.
template<class Ring>
size_t avoid_parked(const Ring& ring, size_t selected, int priority) noexcept {
    if (priority >= 2 || !ring[selected].valid || !ring[selected].hold.readers) return selected;
    size_t best = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& slot = ring[i];
        if (!slot.valid) return i;
        if (slot.hold.readers || slot.pin_priority >= 2) continue;
        if (best == ring.size() || slot.pin_priority < ring[best].pin_priority ||
            (slot.pin_priority == ring[best].pin_priority && slot.last_used_seq < ring[best].last_used_seq))
            best = i;
    }
    return best;
}

template<class Model>
class ScopedSnapshotHold {
    Model& owner;
    uint64_t generation;
public:
    ScopedSnapshotHold(Model& model, bool enabled)
        : owner(model), generation(enabled ? owner.hold_latest_snapshot() : 0) {}
    ScopedSnapshotHold(const ScopedSnapshotHold&) = delete;
    ScopedSnapshotHold& operator=(const ScopedSnapshotHold&) = delete;
    ~ScopedSnapshotHold() {
        if (generation) owner.release_snapshot_hold(generation);
    }
};

} // namespace mi
