#pragma once

#include "json.hpp"
#include <algorithm>
#include <vector>

namespace mi {

// Restrict this experiment to an unambiguous, explicitly special Qwen
// message terminator. Preserve the IDs already specified in the model.
inline bool append_dense_message_end(const Json& cfg, const Json& tok,
                                     int vocab, std::vector<int>& ids) {
    if (!cfg["eos_token"].is_string() || cfg["eos_token"].as_string() != "<|im_end|>" ||
        !tok["added_tokens"].is_array()) return false;
    const auto& added = tok["added_tokens"].as_array();
    int candidate = -1;
    for (const auto& t : added) {
        if (!t["content"].is_string() || t["content"].as_string() != "<|im_end|>") continue;
        if (candidate >= 0 || !t["special"].as_bool(false) || !t["id"].is_int()) return false;
        const int64_t index = t["id"].as_int();
        if (index < 0 || index >= vocab) return false;
        candidate = static_cast<int>(index);
    }
    if (candidate < 0 || std::count_if(added.begin(), added.end(), [candidate](const Json& t) {
            return t["id"].is_int() && t["id"].as_int() == candidate;
        }) != 1) return false;
    if (std::find(ids.begin(), ids.end(), candidate) == ids.end()) ids.push_back(candidate);
    return true;
}

} // namespace mi
