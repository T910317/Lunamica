#pragma once

#include <atomic>
#include <bit>

namespace q4m {

// One instance per admitted async pack. Bit b always describes sub-block b.
// Retaining this record does not retain callbacks, models or IOSurfaces.
class AsyncProjection {
public:
    enum class Error : unsigned { Service = 1, Backing, Callback, Submit };
    struct Snapshot {
        int subs, left;
        unsigned started, returned, entered, validated, finished, skipped, duplicate, sealed;
        unsigned service_error, backing_error, callback_error, submit_error;
    };

    // AneProj::submit validates 1..8 against the fixed per-slot call array.
    explicit AsyncProjection(int count) : expected((1u << count) - 1) {}

    void start(int b) noexcept { started.fetch_or(1u << b); }
    void returned(int b) noexcept { returned_mask.fetch_or(1u << b); }
    bool enter(int b) noexcept {
        const unsigned bit = 1u << b;
        if (!(entered.fetch_or(bit) & bit)) return true;
        duplicate.fetch_or(bit);
        return false;
    }
    void validated(int b) noexcept { valid.fetch_or(1u << b); }
    void fail(int b, Error error) noexcept {
        const unsigned bit = 1u << b;
        switch (error) {
            case Error::Service: service_error.fetch_or(bit); break;
            case Error::Backing: backing_error.fetch_or(bit); break;
            case Error::Callback: callback_error.fetch_or(bit); break;
            case Error::Submit: submit_error.fetch_or(bit); break;
        }
    }

    // Only the submission loop may skip an unstarted call. A thrown submit
    // is ambiguous: its callback remains the sole authority to release it.
    void skip(int b) noexcept {
        const unsigned bit = 1u << b;
        if (started.load() & bit) return;
        skipped.fetch_or(bit);
        mark(bit); // the submission loop has not sealed yet
    }
    bool finish(int b) noexcept {
        const unsigned bit = 1u << b;
        return (entered.load() & bit) && mark(bit);
    }
    bool seal() noexcept { return mark(seal_bit); }

    Snapshot snapshot() const noexcept {
        // Other stages can advance independently. Derive left and finished
        // from the same read even when the last callback is running.
        const unsigned done = gate.load(std::memory_order_acquire);
        return {std::popcount(expected), std::popcount(expected & ~done),
                started.load(), returned_mask.load(), entered.load(), valid.load(),
                done & expected, skipped.load(), duplicate.load(), unsigned(bool(done & seal_bit)),
                service_error.load(), backing_error.load(), callback_error.load(), submit_error.load()};
    }

private:
    // Submission may throw *after* an inline callback. Include loop exit in
    // the same RMW order as all completions so only one thread may publish,
    // and never before the submitter has recorded that error.
    static constexpr unsigned seal_bit = 1u << 8;
    const unsigned expected;
    std::atomic<unsigned> gate{0}, started{0}, returned_mask{0}, entered{0}, valid{0};
    std::atomic<unsigned> skipped{0}, duplicate{0};
    std::atomic<unsigned> service_error{0}, backing_error{0}, callback_error{0}, submit_error{0};

    bool mark(unsigned bit) noexcept {
        const unsigned before = gate.fetch_or(bit, std::memory_order_acq_rel);
        return !(before & bit) && (before | bit) == (expected | seal_bit);
    }
};

} // namespace q4m
