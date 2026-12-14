// Caller supplies only the number of ASCII digits. The model chooses their values.
#pragma once

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace mi::server_detail {

class FixedDigits {
    int remaining_ = 0;
    std::vector<std::pair<int, int>> choices_;
    std::vector<float> scratch_;
    static constexpr float blocked = -std::numeric_limits<float>::infinity();

    static bool valid(std::string_view s, int limit) {
        return !s.empty() && s.size() <= static_cast<size_t>(limit) &&
            s.find_first_not_of("0123456789") == std::string_view::npos;
    }

public:
    bool enabled() const { return !scratch_.empty(); }
    int remaining() const { return remaining_; }

    bool prepare(const Json& width, const Tokenizer& tok, int vocab, int cap,
                 const std::vector<int>& eos) {
        if (!width.is_int() || width.as_int() < 1 || width.as_int() > 128 ||
            width.as_int() > cap || vocab <= 0) return false;
        remaining_ = static_cast<int>(width.as_int());
        unsigned singles = 0;
        for (int i = 0; i < std::min(vocab, tok.vocab_size()); ++i) {
            if (tok.is_special(i)) continue;
            auto s = tok.token_sv(i);
            if (!valid(s, remaining_) || tok.decode_token(i, true) != s) continue;
            if (std::find(eos.begin(), eos.end(), i) != eos.end()) continue;
            choices_.emplace_back(i, static_cast<int>(s.size()));
            if (s.size() == 1) singles |= 1u << (s[0] - '0');
        }
        if (singles != 0x3ffu) return false;
        scratch_.assign(vocab, blocked);
        return true;
    }

    const float* mask(const float* logits) {
        bool any = false;
        if (logits) {
            for (const auto& [id, len] : choices_) {
                const bool ok = len <= remaining_ && std::isfinite(logits[id]);
                scratch_[id] = ok ? logits[id] : blocked;
                any |= ok;
            }
        }
        if (!any) throw std::runtime_error("no finite digit candidates");
        return scratch_.data();
    }

    bool consume(std::string_view piece) {
        if (!valid(piece, remaining_)) throw std::runtime_error("invalid digit token");
        remaining_ -= static_cast<int>(piece.size());
        return remaining_ == 0;
    }
};

} // namespace mi::server_detail
