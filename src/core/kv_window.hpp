#pragma once

#include <cstdint>

namespace mi {

// A cancellable GPU text prefill may hand off to a short request long
// before reaching the context cap. Keep the initial reservation on a
// complete chunk boundary. The engine still validates the entire context.
inline int first_kv_reservation(int start, int count, int cap, int chunk, bool enabled) noexcept {
    constexpr int window = 16384;
    const int64_t slack = int64_t(cap) - start - count;
    if (!enabled || start < 0 || count < 2 * window || slack < 0 || slack > 4096 ||
        chunk <= 0 || window % chunk != 0) {
        return count;
    }
    return window;
}

} // namespace mi
