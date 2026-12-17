// Opt-in preflight for Lunamica Qwen4 OpenAI chat, using the same parser as generation.
// Text and tool declarations only. Require an explicit positive output reservation.
#pragma once
#include "api_schemas.hpp"
#include <stdexcept>

namespace mi::server_detail {
struct ChatBudget {
    size_t prompt;
    size_t reserve;
    size_t window;
    bool fits() const { return prompt <= window && reserve <= window - prompt; }
};

inline ChatBudget qwen4_chat_budget(const Tokenizer& tok, const Json& req, size_t window,
                                   const std::string& default_effort, bool qwen4_tools = false) {
    if (req.contains("stop") || req.contains("stop_sequences") || req.contains("lunamica_digits") ||
        req.contains("lunamica_prose")) {
        throw std::invalid_argument("unsupported stop or constrained decoding");
    }
    if (!window || !req.is_object() || req.contains("max_tokens") == req.contains("max_completion_tokens")) {
        throw std::invalid_argument("expected a window and one output limit");
    }
    const auto& limit = req[req.contains("max_tokens") ? "max_tokens" : "max_completion_tokens"];
    if (!limit.is_int() || limit.as_int() <= 0 || limit.as_int() > 2147483647) {
        throw std::invalid_argument("invalid output limit");
    }
    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> images;
    std::vector<std::string> tools;
    std::vector<size_t> breakpoints;
    std::string effort, error;
    bool system_first = false, suppress = false;
    Qwen4ToolPolicy policy;
    if (!parse_openai_chat_payload(req, msgs, images, tools, breakpoints, effort, system_first,
                                   suppress, error, false, default_effort, qwen4_tools ? &policy : nullptr) || !images.empty()) {
        throw std::invalid_argument("expected supported chat without images");
    }
    const auto ids = tok.encode_chat_template(msgs, true, effort, tools, nullptr, system_first,
                                              nullptr, breakpoints);
    if (ids.empty()) throw std::invalid_argument("empty prompt");
    return {ids.size(), static_cast<size_t>(limit.as_int()), window};
}
} // namespace mi::server_detail
