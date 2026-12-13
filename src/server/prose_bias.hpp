// Request-local opt-in for prose. Nothing is removed from decoded text.
#pragma once

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace mi::server_detail {

class ProseBias {
    std::vector<float> cost_, scratch_;
public:
    bool enabled() const { return !cost_.empty(); }

    bool prepare(const Json& opt, const Tokenizer& tok, int vocab) {
        if (!opt.is_object() || !opt["latin_penalty"].is_number() || vocab <= 0) return false;
        for (const auto& entry : opt.as_object()) {
            if (entry.first != "latin_penalty" && entry.first != "keep") return false;
        }
        const double penalty = opt["latin_penalty"].as_double();
        if (!std::isfinite(penalty) || penalty < 0 || penalty > 20) return false;
        if (opt.contains("keep")) {
            if (!opt["keep"].is_array() || opt["keep"].as_array().size() > 64) return false;
            for (const auto& v : opt["keep"].as_array()) {
                if (!v.is_string() || v.as_string().empty() || v.as_string().size() > 64) return false;
            }
        }
        if (penalty == 0) return true;
        cost_.assign(vocab, 0);
        scratch_.resize(vocab);
        // Qwen4 byte-level BPE preserves ASCII letters as themselves. Do not
        // interpret the high bytes of partial UTF-8 tokens as Unicode letters.
        for (int i = 0; i < std::min(vocab, tok.vocab_size()); ++i) {
            if (tok.is_special(i)) continue;
            for (unsigned char c : tok.token_sv(i)) {
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                    cost_[i] = static_cast<float>(penalty);
                    break;
                }
            }
        }
        // Exempt token pieces in both common contexts. A soft preference,
        // not a grammar: it neither requires nor guarantees the exact words.
        if (opt.contains("keep")) {
            for (const auto& v : opt["keep"].as_array()) {
                for (const auto& term : {v.as_string(), " " + v.as_string()}) {
                    for (int id : tok.encode(term, false))
                        if (id >= 0 && id < vocab) cost_[id] = 0;
                }
            }
        }
        return true;
    }

    const float* apply(const float* logits) {
        if (!enabled() || !logits) return logits;
        for (size_t i = 0; i < cost_.size(); ++i) scratch_[i] = logits[i] - cost_[i];
        return scratch_.data();
    }
};

} // namespace mi::server_detail
