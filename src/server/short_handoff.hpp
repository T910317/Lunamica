#pragma once

#include <algorithm>
#include <cstdint>
#ifdef LUNAMICA_RUST
#include "lunamica_policy.h"
#endif

namespace mi::server_detail {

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

inline bool recheck_cpp(int round, int prev, int pos, int end, int waiting) {
    return round >= 1 && round <= 2 && prev > 0 && waiting > 0 &&
        int64_t(pos) - prev >= 2048 && int64_t(end) - pos >= 512;
}

inline bool recheck_short(int round, int prev, int pos, int end, int waiting) {
#ifdef LUNAMICA_RUST
    return luna_recheck_v1(round, prev, pos, end, waiting);
#else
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
