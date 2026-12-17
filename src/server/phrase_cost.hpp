// Match emitted bytes only. Tokens can split a Unicode scalar.
#pragma once

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace mi::server_detail {

class PhraseCost {
    std::string word_, tail_;
    std::vector<std::vector<int>> next_;
    float amount_ = 0;

public:
    void start(const std::string& word, float penalty) {
        word_ = word;
        tail_.clear();
        next_.assign(word_.size(), {});
        amount_ = penalty;
    }

    bool enabled() const { return !word_.empty() && amount_ > 0; }

    // True means the static per-token table can apply the full cost.
    bool index(int id, std::string_view piece) {
        if (!enabled()) return false;
        if (piece.find(word_) != std::string_view::npos) return true;
        for (size_t k = 1; k < word_.size(); ++k) {
            const auto rest = std::string_view(word_).substr(k);
            if (piece.substr(0, rest.size()) == rest) next_[k].push_back(id);
        }
        return false;
    }

    void observe(std::string_view piece) {
        if (!enabled()) return;
        tail_.append(piece);
        if (tail_.size() >= word_.size()) tail_.erase(0, tail_.size() - word_.size() + 1);
    }

    void apply(const float* raw, float* out) const {
        for (size_t k = 1; k <= tail_.size(); ++k) {
            if (tail_.compare(tail_.size() - k, k, word_, 0, k) != 0) continue;
            // Overlapping matches and other preferences never stack.
            for (int i : next_[k]) out[i] = std::min(out[i], raw[i] - amount_);
        }
    }
};

} // namespace mi::server_detail
