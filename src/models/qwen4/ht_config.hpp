#pragma once
#include "json.hpp"

// The HT01 checkpoint uses 64-element MLX affine groups. Widths in the
// safetensors header are ambiguous without this independent metadata check.
namespace q4m {
inline bool ht_mixed(const mi::Json& cfg) {
    const auto& qa = cfg["quantization"];
    const auto& qb = cfg["quantization_config"];
    if (qa["bits"].as_double() != 6 && qb["bits"].as_double() != 6) return false;
    for (const mi::Json* q : {&qa, &qb}) {
        if (!q->is_object()) continue;
        auto check = [](const mi::Json& v, bool root) {
            const double bits = v["bits"].as_double();
            if ((bits != 6 && (root || bits != 8)) || v["group_size"].as_double() != 64 ||
                (v.contains("mode") && v["mode"].as_string() != "affine"))
                throw std::runtime_error("qwen4: expected native MLX 6/8-bit affine g64 metadata");
        };
        check(*q, true);
        for (const auto& entry : q->as_object())
            if (entry.second.is_object()) check(entry.second, false);
    }
    return true;
}
inline bool ht_requested(const std::string& path) {
    return !path.empty() && path != "off" && path != "none" && path != "auto";
}
}
