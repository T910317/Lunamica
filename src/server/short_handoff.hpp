#pragma once

#include <algorithm>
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

// One original snapshot; never extend the count in response to new arrivals.
// The clock limits new starts. It does not interrupt an already admitted guest.
template <class Cancel, class Handoff, class Elapsed>
int bounded_handoffs(int waiting, bool& aborted, Cancel cancelled, Handoff handoff, Elapsed elapsed) {
    int served = short3_handoffs(waiting, aborted, cancelled, handoff);
    if (served < 3 || aborted) return served;
#ifdef LUNAMICA_RUST
    const auto extra = luna_extra_short_v1;
#else
    const auto extra = extra_short_cpp;
#endif
    while (extra(waiting, served, elapsed())) {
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
