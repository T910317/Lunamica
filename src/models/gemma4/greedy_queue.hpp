#pragma once

#include <algorithm>
#include <vector>

namespace mi::gemma4_queue {

// A prepared result can still be consumed on the final step. Only creating
// another candidate needs a second token of budget and room in both limits.
constexpr bool room(int after, int budget) {
    return budget > 1 && after < 8192;
}

constexpr bool use(bool enabled, bool read_logits, bool has_cancel_check, bool pending, int after, int budget) {
    return enabled && !read_logits && !has_cancel_check && (pending || room(after, budget));
}

constexpr bool matches(int saved_position, int saved_input, int position, int token) {
    return saved_position == position && saved_input == token;
}

constexpr bool prepare(int after, int budget, int max_seq_len) {
    return room(after, budget) && after < max_seq_len;
}

constexpr bool submit_early(int streak, bool candidate) {
    return streak > 32 && candidate;
}

inline bool keep(int token, const std::vector<int>& eos) {
    return std::find(eos.begin(), eos.end(), token) == eos.end();
}

} // namespace mi::gemma4_queue
