#pragma once
#include <cstdint>
#include <stdexcept>

namespace q4m {
struct AffineWidth { uint32_t in, bits; };
// A group of 64 takes exactly 2 * bits uint32 words, even when scalars span words.
inline AffineWidth affine_width(int64_t groups, int64_t words) {
    if (groups <= 0 || groups > UINT32_MAX / 64 || words <= 0 || words % (2 * groups))
        throw std::runtime_error("invalid g64 affine dimensions");
    const auto bits = words / (2 * groups);
    if (bits != 4 && bits != 6 && bits != 8) throw std::runtime_error("expected 4, 6 or 8-bit affine");
    return {uint32_t(groups * 64), uint32_t(bits)};
}
}
