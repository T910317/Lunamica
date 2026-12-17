#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#ifdef LUNAMICA_RUST
#include "lunamica_policy.h"
#endif

namespace mi::server_detail {

inline bool interactive_cpp(uint8_t mode, uint64_t prompt, int64_t limit) {
    if (prompt == 0 || prompt > 512) return false;
    if (mode == 1) return limit >= 65 && limit <= 1500;
    return mode == 2 && limit >= 1 && limit <= 384;
}

inline bool interactive_candidate(uint8_t mode, uint64_t prompt, int64_t limit) {
#ifdef LUNAMICA_RUST
    return luna_interactive_v1(mode, prompt, limit);
#else
    return interactive_cpp(mode, prompt, limit);
#endif
}

inline uint8_t tool_turn_cpp(uint8_t eligible, uint8_t thinking, uint64_t prompt, int64_t limit) {
    if (eligible != 1 || thinking > 1 || limit <= 0) return 0;
    if (prompt >= 4096) return 1;
    return !thinking && interactive_cpp(2, prompt, limit) ? 2 : 0;
}

inline uint8_t tool_turn(uint8_t eligible, uint8_t thinking, uint64_t prompt, int64_t limit) {
#ifdef LUNAMICA_RUST
    return luna_tool_turn_v1(eligible, thinking, prompt, limit);
#else
    return tool_turn_cpp(eligible, thinking, prompt, limit);
#endif
}

inline bool prompt_only_cpp(uint8_t enabled, uint8_t timed, uint8_t extended,
                            uint8_t stored, uint8_t plain, uint8_t clean) {
    return enabled == 1 && timed == 1 && extended == 1 &&
           stored == 1 && plain == 1 && clean == 1;
}

inline bool prompt_only(uint8_t enabled, uint8_t timed, uint8_t extended,
                        uint8_t stored, uint8_t plain, uint8_t clean) {
#ifdef LUNAMICA_RUST
    return luna_prompt_only_v1(enabled, timed, extended, stored, plain, clean);
#else
    return prompt_only_cpp(enabled, timed, extended, stored, plain, clean);
#endif
}

inline bool auto_guest_cpp(uint8_t enabled, uint8_t eligible, uint8_t thinking, uint8_t required,
                           uint64_t prompt, int64_t limit) {
    return enabled == 1 && eligible == 1 && !thinking && !required && prompt > 512 &&
           prompt <= 768 && limit >= 1 && limit <= 384;
}

inline bool auto_guest(uint8_t enabled, uint8_t eligible, uint8_t thinking, uint8_t required,
                       uint64_t prompt, int64_t limit) {
#ifdef LUNAMICA_RUST
    return luna_auto_guest_v1(enabled, eligible, thinking, required, prompt, limit);
#else
    return auto_guest_cpp(enabled, eligible, thinking, required, prompt, limit);
#endif
}

inline bool tool_prefix_cpp(uint8_t eligible, int32_t start, int32_t cut, int32_t total) {
    const int64_t tail = int64_t(total) - cut;
    return eligible == 1 && start >= 0 && int64_t(cut) - start >= 4096 && tail >= 2 && tail < 4096;
}

inline bool tool_prefix(uint8_t eligible, int32_t start, int32_t cut, int32_t total) {
#ifdef LUNAMICA_RUST
    return luna_tool_prefix_v1(eligible, start, cut, total);
#else
    return tool_prefix_cpp(eligible, start, cut, total);
#endif
}

inline bool cold_guest_cpp(uint8_t eligible, int32_t start, int32_t cut, int32_t total, int32_t behind) {
    const int64_t tail = int64_t(total) - cut;
    return eligible == 1 && start == 0 && behind > 0 && total >= 256 && total <= 512 &&
           cut >= 128 && tail >= 2 && tail < 256;
}

inline bool cold_guest(uint8_t eligible, int32_t start, int32_t cut, int32_t total, int32_t behind) {
#ifdef LUNAMICA_RUST
    return luna_cold_guest_v1(eligible, start, cut, total, behind);
#else
    return cold_guest_cpp(eligible, start, cut, total, behind);
#endif
}

inline bool tool_span_cpp(uint8_t eligible, int32_t start, int32_t cut, int32_t total) {
    return eligible == 1 && start >= 0 && int64_t(cut) - start >= 4096 && int64_t(total) - cut >= 4096;
}

inline bool tool_span(uint8_t eligible, int32_t start, int32_t cut, int32_t total) {
#ifdef LUNAMICA_RUST
    return luna_tool_span_v1(eligible, start, cut, total);
#else
    return tool_span_cpp(eligible, start, cut, total);
#endif
}

// Advance [from, to) through an optional implicit RAM cut. A cancelled
// segment or a failed position check must not execute the next segment.
template <class Run, class Pin>
bool advance_cut(int from, int to, int cut, Run run, Pin pin) {
    if (from < cut && cut <= to) {
        if (!run(from, cut) || !pin(cut)) return false;
        from = cut;
    }
    return from == to || run(from, to);
}

inline int64_t loan_us_cpp(int used, int64_t elapsed_us) {
    if (used < 0 || used >= 8 || elapsed_us < 0 || elapsed_us > 4100000) return 0;
    return std::min<int64_t>(2000000, 4500000 - elapsed_us);
}

inline int64_t mixed_loan_us(int used, int64_t elapsed_us) {
#ifdef LUNAMICA_RUST
    return luna_loan_us_v1(used, elapsed_us);
#else
    return loan_us_cpp(used, elapsed_us);
#endif
}

inline int64_t spare_us_cpp(int initial, int fresh, int used, int64_t elapsed_us) {
    if (used < 8 || used >= 10 || initial <= used || fresh < 4096 ||
        elapsed_us < 0 || elapsed_us > 3300000) return 0;
    return std::min<int64_t>(2000000, 4500000 - elapsed_us);
}

inline int64_t spare_loan_us(int initial, int fresh, int used, int64_t elapsed_us) {
#ifdef LUNAMICA_RUST
    return luna_spare_us_v1(initial, fresh, used, elapsed_us);
#else
    return spare_us_cpp(initial, fresh, used, elapsed_us);
#endif
}

// The queue can grow outside infer_mtx. Recheck at grant and never convert
// a spare interactive turn to unrestricted text, even if priority changes.
inline bool spare_ready(int remaining, int waiting, int priority) {
    return remaining > 0 && waiting == remaining && priority == 0;
}

inline int64_t burst_us_cpp(int fresh, int used, int64_t elapsed_us, uint8_t mixed, int initial) {
    if (fresh < 0 || used < 0 || elapsed_us < 0 || mixed > 1 || initial < 0) return 0;
    const int burst = mixed ? 0 : std::min(2 * (fresh / 2048), std::clamp(initial - 8, 0, 8));
    const int extra = std::clamp(fresh / 32768 - 1, 0, 4);
    if (used >= 8 + std::max(extra, burst)) return 0;
    const int64_t remaining = (mixed ? 4500000 : 2500000) +
        std::max(500000 * extra, 250000 * burst) - elapsed_us;
    if (!mixed) return remaining > 0 ? 2000000 : 0;
    return remaining >= 400000 ? std::min<int64_t>(2000000, remaining) : 0;
}

inline int64_t progress_us_cpp(int fresh, int used, int64_t elapsed_us, uint8_t mixed) {
    return burst_us_cpp(fresh, used, elapsed_us, mixed, 0);
}

inline int64_t earned_us_cpp(int fresh, int used, int64_t elapsed_us, int initial,
                             int64_t minimum = 1200000) {
    if (fresh < 8192 || used < 1 || used >= 16 || elapsed_us < 0 || initial <= 8 || initial <= used) return 0;
    const int bonus = std::min({initial - 8, 8, 2 * (fresh / 4096 - 1)});
    const int64_t remaining = 4500000 + 625000 * bonus - elapsed_us;
    if (used >= 8 + bonus || remaining < minimum) return 0;
    return std::min<int64_t>(remaining, 2000000);
}

inline int64_t last_us_cpp(int fresh, int used, int64_t elapsed_us, int initial) {
    if (used < 8 || used >= 16 || initial != used + 1) return 0;
    return earned_us_cpp(fresh, used, elapsed_us, initial, 1000000);
}

inline int64_t backlog_us_cpp(int fresh, int used, int64_t elapsed_us, int initial) {
    return used >= 8 ? earned_us_cpp(fresh, used, elapsed_us, initial) : 0;
}

inline int64_t early_us_cpp(int fresh, int used, int64_t elapsed_us, int initial) {
    if (used >= 8 || progress_us_cpp(fresh, used, elapsed_us, 1)) return 0;
    return earned_us_cpp(fresh, used, elapsed_us, initial);
}

inline bool timed_text_cpp(int initial, int priority, int left, int waiting, int live, int safe) {
    const int64_t used = int64_t(initial) - left;
    return used >= 8 && used < 16 && priority > 8 && priority < initial &&
           left == waiting && live > 0 && live == safe && int64_t(priority) - used == live;
}

inline auto loan_deadline(std::chrono::steady_clock::time_point start, int64_t us) {
    return start + std::chrono::microseconds(us);
}

inline bool before_deadline(std::chrono::steady_clock::time_point now,
                            std::chrono::steady_clock::time_point deadline) {
    return now < deadline;
}

inline bool ticket_matches(bool interactive, uint64_t serial, bool metered, uint64_t through,
                           uint64_t interactive_through = 0) {
    if (through) return metered && !interactive && serial && serial <= through;
    if (interactive_through) return metered && interactive && serial && serial <= interactive_through;
    return interactive == metered;
}

inline int64_t advance_us_cpp(int fresh, int span, int used, int64_t elapsed_us, uint8_t mode) {
    if (mode < 1 || mode > 2 || used < 8 || used >= 10 || elapsed_us < 0 ||
        fresh < 8192 || int64_t(span) - fresh < 512 || span < 66048) return 0;
    const bool two = span >= 98816;
    if (!two && mode == 1 && used == 9) return 0;
    const int64_t left = (two ? 5500000 : 5000000) - elapsed_us;
    return left >= 400000 ? std::min<int64_t>(left, 2000000) : 0;
}

// Positions are absolute. Never credit a cache hit or refill after replay.
struct ProgressWindow {
    int base, end;
    int initial = 0;
    int backlog = 0;
    int priority_initial = 0;
    uint64_t through = 0;
    uint64_t interactive_through = 0;
    bool last_loan = false;
    uint8_t advance_mode = 0;
    // Only the lifetime of this owner's temporary save changes. Repeated
    // saves and parked readers still veto retirement in the state bank.
    bool release_small_save(bool enabled, uint8_t tool_role) const {
        return enabled && advance_mode && !initial && !backlog && tool_role == 1;
    }
    int64_t advance(int pos, int used, int64_t elapsed_us, bool mixed) const {
        if (!advance_mode || !mixed || initial || backlog || base < 0 || pos < base || pos > end)
            return 0;
#ifdef LUNAMICA_RUST
        return luna_advance_us_v1(pos - base, end - base, used, elapsed_us, advance_mode);
#else
        return advance_us_cpp(pos - base, end - base, used, elapsed_us, advance_mode);
#endif
    }
    bool timed_text(int left, int waiting, int priority, int safe) const {
        if (!through) return false;
#ifdef LUNAMICA_RUST
        return luna_timed_text_v1(backlog, priority_initial, left, waiting, priority, safe);
#else
        return timed_text_cpp(backlog, priority_initial, left, waiting, priority, safe);
#endif
    }
    int64_t ordinary(int pos, int used, int64_t elapsed_us, bool mixed) const {
        if (base < 0 || pos < base || pos > end) return 0;
#ifdef LUNAMICA_RUST
        return luna_burst_us_v1(pos - base, used, elapsed_us, mixed, initial);
#else
        return burst_us_cpp(pos - base, used, elapsed_us, mixed, initial);
#endif
    }
    int64_t grant(int pos, int used, int64_t elapsed_us, bool mixed) const {
        const auto normal = ordinary(pos, used, elapsed_us, mixed);
        if (normal || !mixed || backlog <= 8 || initial || base < 0 || pos < base || pos > end)
            return normal;
        // The caller must still check the live queue at grant time. A
        // metered invitation debits the same attempt and cumulative clock.
        if (interactive_through && used < 8) {
#ifdef LUNAMICA_RUST
            return luna_early_us_v1(pos - base, used, elapsed_us, backlog);
#else
            return early_us_cpp(pos - base, used, elapsed_us, backlog);
#endif
        }
        if (last_loan && interactive_through && used >= 8 && used < 16 && backlog == used + 1) {
#ifdef LUNAMICA_RUST
            return luna_last_us_v1(pos - base, used, elapsed_us, backlog);
#else
            return last_us_cpp(pos - base, used, elapsed_us, backlog);
#endif
        }
#ifdef LUNAMICA_RUST
        return luna_backlog_us_v1(pos - base, used, elapsed_us, backlog);
#else
        return backlog_us_cpp(pos - base, used, elapsed_us, backlog);
#endif
    }
    // A dead priority ticket can hide all interactive waiters until
    // ordinary credit returns. Only sweep when that would block an advance.
    bool sweep_due(int prev, int pos, int used, int64_t elapsed_us, bool mixed,
                   int waiting, int priority) const {
        return (priority > 0 || waiting > 8) && int64_t(pos) - prev >= 2048 &&
               advance(pos, used, elapsed_us, mixed) && !ordinary(pos, used, elapsed_us, mixed);
    }
    // A bonus check may expire while saving a snapshot. Never retry a
    // permit already opened (including timeout), or after losing state.
    bool retry(int checkpoint, int resume, bool saved_mixed, bool offered, int used) const {
        const bool missed_advance = advance_mode && !initial && !backlog && used >= 8 && used < 10;
        return (missed_advance || (backlog > 8 && (used >= 8 || (interactive_through && used > 0)))) &&
               saved_mixed && !offered && checkpoint == resume;
    }
    bool recheck(int round, int used, int64_t elapsed_us, bool mixed,
                 int prev, int pos, int waiting, int priority = 0, int safe = 0) const {
        // Each completed round consumed at least one invitation. Failed
        // invitations also count. Check the actual position again at dispatch.
        return round > 0 && used >= round && prev > base && waiting > 0 &&
            int64_t(pos) - prev >= 2048 && int64_t(end) - pos >= 512 &&
            (ordinary(pos, used, elapsed_us, mixed) > 0 ||
             (waiting <= 8 && priority == 0 && advance(pos, used, elapsed_us, mixed) > 0) ||
             (backlog > used && (spare_ready(backlog - used, waiting, priority) ||
              timed_text(backlog - used, waiting, priority, safe)) &&
              grant(pos, used, elapsed_us, mixed) > 0));
    }
};

inline bool park_cpp(uint8_t guest, int generated, int64_t elapsed_us, int64_t loan_us) {
    return guest == 1 && generated > 0 && (generated >= 112 || elapsed_us >= loan_us);
}

inline bool park_guest(bool guest, int generated, int64_t elapsed_us, int64_t loan_us) {
#ifdef LUNAMICA_RUST
    return luna_park_v2(guest, generated, elapsed_us, loan_us);
#else
    return park_cpp(guest, generated, elapsed_us, loan_us);
#endif
}

inline int short3_budget_cpp(int waiting) {
    return std::clamp(waiting, 0, 3);
}

// Take one count, not a list of request pointers. Each handoff returns with
// infer_mtx held again. Late arrivals cannot extend this snapshot's budget.
template <class Cancel, class Handoff>
int short3_handoffs(int waiting, bool& aborted, Cancel cancelled, Handoff handoff) {
#ifdef LUNAMICA_RUST
    const int budget = luna_short3_v1(waiting);
#else
    const int budget = short3_budget_cpp(waiting);
#endif
    int served = 0;
    while (served < budget) {
        if (cancelled()) {
            aborted = true;
            break;
        }
        if (!handoff()) break;
        ++served;
    }
    return served;
}

inline bool admit8_cpp(int used, int64_t elapsed_us) {
    return used >= 0 && used < 8 && elapsed_us >= 0 && elapsed_us < 2500000;
}

inline bool admit8(int used, int64_t elapsed_us) {
#ifdef LUNAMICA_RUST
    return luna_admit8_v1(used, elapsed_us);
#else
    return admit8_cpp(used, elapsed_us);
#endif
}

inline bool recheck8_cpp(int round, int prev, int pos, int end, int waiting) {
    return round >= 1 && round < 8 && prev > 0 && waiting > 0 &&
        int64_t(pos) - prev >= 2048 && int64_t(end) - pos >= 512;
}

inline bool recheck_cpp(int round, int prev, int pos, int end, int waiting) {
    return round <= 2 && recheck8_cpp(round, prev, pos, end, waiting);
}

inline bool recheck_short(int round, int prev, int pos, int end, int waiting, bool late = false) {
#ifdef LUNAMICA_RUST
    if (late) return luna_recheck8_v1(round, prev, pos, end, waiting);
    return luna_recheck_v1(round, prev, pos, end, waiting);
#else
    if (late) return recheck8_cpp(round, prev, pos, end, waiting);
    return recheck_cpp(round, prev, pos, end, waiting);
#endif
}

inline bool extra_short_cpp(int waiting, int served, int64_t ms) {
    return served >= 3 && served < 7 && served < waiting && ms >= 0 && ms < 1500;
}

inline bool drain_cpp(uint8_t eligible, int round, int prior, int waiting, int served, int64_t ms) {
    return eligible == 1 && round == 2 && prior >= 3 && prior <= 4 &&
        waiting <= 8 - prior && served >= 3 && served < waiting && ms >= 1500 && ms < 3000;
}

inline bool drain(uint8_t eligible, int round, int prior, int waiting, int served, int64_t ms) {
#ifdef LUNAMICA_RUST
    return luna_drain_v1(eligible, round, prior, waiting, served, ms);
#else
    return drain_cpp(eligible, round, prior, waiting, served, ms);
#endif
}

inline bool drain_ready(int remaining, int waiting, int priority) {
    return remaining >= 1 && remaining <= 2 && waiting == remaining && priority == 0;
}

struct NoTail {
    bool operator()(int, int64_t) const { return false; }
};

// One original snapshot; never extend the count in response to new arrivals.
// The clock limits new starts. It does not interrupt an already admitted guest.
template <class Cancel, class Handoff, class Elapsed, class Tail = NoTail>
int bounded_handoffs(int waiting, bool& aborted, Cancel cancelled, Handoff handoff, Elapsed elapsed,
                     Tail tail = {}) {
    int served = short3_handoffs(waiting, aborted, cancelled, handoff);
    if (served < 3 || aborted) return served;
#ifdef LUNAMICA_RUST
    const auto extra = luna_extra_short_v1;
#else
    const auto extra = extra_short_cpp;
#endif
    while (served < waiting && served < 7) {
        const auto ms = elapsed();
        if (!extra(waiting, served, ms) && !tail(served, ms)) break;
        if (cancelled()) {
            aborted = true;
            break;
        }
        if (!handoff()) break;
        ++served;
    }
    return served;
}

} // namespace mi::server_detail
