// Request-local opt-in for prose. Nothing is removed from decoded text.
#pragma once

#include "json.hpp"
#include "output_fsm.hpp"
#include "tokenizer.hpp"
#include "phrase_cost.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace mi::server_detail {

class ProseBias {
    std::vector<float> cost_, scratch_;
    PhraseCost phrase_;

    // Split at leading bytes. A partial scalar from a byte-level token cannot
    // match a complete scalar from the validated preference string.
    static std::string_view take_char(std::string_view& s) {
        size_t n = 1;
        while (n < s.size() && (static_cast<unsigned char>(s[n]) & 0xc0) == 0x80) ++n;
        auto part = s.substr(0, n);
        s.remove_prefix(n);
        return part;
    }
public:
    bool enabled() const { return !cost_.empty(); }

    void observe(std::string_view piece) { phrase_.observe(piece); }

    bool prepare(const Json& opt, const Tokenizer& tok, int vocab) {
        if (!opt.is_object() || !opt["latin_penalty"].is_number() || vocab <= 0) return false;
        for (const auto& entry : opt.as_object()) {
            if (entry.first != "latin_penalty" && entry.first != "keep" &&
                entry.first != "schema_keep" && entry.first != "discourage_chars" &&
                entry.first != "char_penalty" && entry.first != "discourage_phrase" &&
                entry.first != "phrase_penalty") return false;
        }
        const double penalty = opt["latin_penalty"].as_double();
        if (!std::isfinite(penalty) || penalty < 0 || penalty > 20) return false;
        if (opt.contains("discourage_chars") != opt.contains("char_penalty")) return false;
        double char_penalty = 0;
        std::unordered_set<std::string_view> chars;
        if (opt.contains("discourage_chars")) {
            std::string_view text = opt["discourage_chars"].as_string();
            if (text.empty() || text.size() > 4096 || mi::text::sanitize_utf8(text) != text ||
                !opt["char_penalty"].is_number()) return false;
            char_penalty = opt["char_penalty"].as_double();
            if (!std::isfinite(char_penalty) || char_penalty < 0 || char_penalty > 20) return false;
            if (char_penalty > 0)
                while (!text.empty()) chars.insert(take_char(text));
        }
        // A renderer can have many short tag and image identifiers. Keep the
        // original total byte budget, and never accept two exemption lists.
        const bool schema = opt.contains("schema_keep");
        if (schema && opt.contains("keep")) return false;
        const auto* key = schema ? "schema_keep" : "keep";
        if (opt.contains(key)) {
            if (!opt[key].is_array() || opt[key].as_array().size() > (schema ? 128u : 64u)) return false;
            size_t bytes = 0;
            for (const auto& v : opt[key].as_array()) {
                if (!v.is_string() || v.as_string().empty() || v.as_string().size() > 64) return false;
                bytes += v.as_string().size();
                if (bytes > 4096) return false;
            }
        }
        if (opt.contains("discourage_phrase") != opt.contains("phrase_penalty")) return false;
        if (opt.contains("discourage_phrase")) {
            // A phrase can span an exempt literal. Reject ambiguous combinations.
            if (schema || (opt.contains("keep") && !opt["keep"].as_array().empty()) ||
                !opt["discourage_phrase"].is_string() || !opt["phrase_penalty"].is_number()) return false;
            const auto& word = opt["discourage_phrase"].as_string();
            const double cost = opt["phrase_penalty"].as_double();
            if (word.empty() || word.size() > 32 || mi::text::sanitize_utf8(word) != word ||
                !std::isfinite(cost) || cost < 0 || cost > 20) return false;
            for (unsigned char c : word) if (c <= 32 || c == 127) return false;
            std::string_view rest = word;
            take_char(rest);
            if (rest.empty()) return false;
            if (cost > 0) phrase_.start(word, static_cast<float>(cost));
        }
        if (penalty == 0 && chars.empty() && !phrase_.enabled()) return true;
        cost_.assign(vocab, 0);
        scratch_.resize(vocab);
        // Qwen4 byte-level BPE preserves ASCII letters as themselves. Do not
        // interpret the high bytes of partial UTF-8 tokens as Unicode letters.
        for (int i = 0; i < std::min(vocab, tok.vocab_size()); ++i) {
            if (tok.is_special(i)) continue;
            if (!chars.empty() || phrase_.enabled()) {
                const auto decoded = tok.decode_token(i, true);
                if (phrase_.index(i, decoded))
                    cost_[i] = static_cast<float>(opt["phrase_penalty"].as_double());
                std::string_view text = chars.empty() ? std::string_view{} : std::string_view(decoded);
                while (!text.empty()) {
                    if (chars.count(take_char(text))) {
                        cost_[i] = std::max(cost_[i], static_cast<float>(char_penalty));
                        break;
                    }
                }
            }
            if (cost_[i] >= penalty) continue;
            for (unsigned char c : tok.token_sv(i)) {
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                    cost_[i] = static_cast<float>(penalty);
                    break;
                }
            }
        }
        // Exempt token pieces in both common contexts. A soft preference,
        // not a grammar: it neither requires nor guarantees the exact words.
        if (opt.contains(key)) {
            for (const auto& v : opt[key].as_array()) {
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
        phrase_.apply(logits, scratch_.data());
        return scratch_.data();
    }
};

} // namespace mi::server_detail
