#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mi {

// The GDN kernels consume one bfloat16 per value head. F32 is a different
// on-disk layout even when all other tensors in the model are already BF16.
// Unaligned shard data is allowed. On failure discard the entire temporary.
inline bool pack_qwen38_f32_alog(const uint8_t* src, size_t nbytes, uint16_t* dst, size_t heads) {
    if (!src || !dst || !heads || nbytes % 4 != 0 || nbytes / 4 != heads) return false;
    for (size_t j = 0; j < heads; ++j) {
        uint32_t u;
        std::memcpy(&u, src + j * sizeof(u), sizeof(u));
        if ((u & 0x7f800000u) == 0x7f800000u) return false;
        // Round to nearest, ties to even, and reject overflow to infinity.
        const uint16_t v = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        if ((v & 0x7f80u) == 0x7f80u) return false;
        dst[j] = v;
    }
    return true;
}

} // namespace mi
