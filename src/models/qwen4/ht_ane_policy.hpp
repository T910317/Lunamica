#pragma once

#include "ht_config.hpp"
#include <cstring>
#include <stdexcept>
#include <string>

namespace q4m {

// The native mixed path is explicit-only. In particular, "auto" must neither
// select adjacent packs nor build or write anything on an existing setup.
inline bool ht_ane_opted(const char* flag) { return flag && std::strcmp(flag, "1") == 0; }

inline bool ht_ane_request(const char* flag, const std::string& dir, const std::string& format,
                           int kv_bits, bool pld, bool peft) {
    if (!ht_requested(dir)) return false;
    if (!ht_ane_opted(flag))
        throw std::runtime_error("qwen4: native mixed weights require --ane-models off unless LUNAMICA_MIXED_ANE=1");
    if (format != "f16" || kv_bits != 16 || pld || !peft)
        throw std::runtime_error("qwen4: mixed ANE requires f16 packs, KV16, --no-pld and output PEFT");
    return true;
}

// Max rows per GPU chunk is 2048. The Core ML code allows at most eight
// sub-blocks, and the existing CLI allows up to 512 rows aligned to 16.
inline bool ht_ane_loadable(bool requested, bool verified, const std::string& format, int rows) {
    return requested && verified && format == "f16" && rows >= 256 && rows <= 512 && rows % 16 == 0;
}

} // namespace q4m
