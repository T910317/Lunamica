#pragma once

#include <string_view>

namespace mi {

// One spelling table shared by metadata inspection, tokenizer startup and dispatch.
// A recognized family alone never establishes tensor or quantization compatibility.
enum class Family { unknown, qwen38, qwen4, inkling2, lfm3, lfm2, gemma4 };

struct ModelFamily {
    Family id;
    std::string_view config;
    std::string_view tokenizer;
};

constexpr ModelFamily model_family(std::string_view type) {
    constexpr ModelFamily families[] = {
        {Family::qwen38, "qwen3_5", "qwen38"},
        {Family::qwen4, "qwen4_moe", "qwen4"},
        {Family::inkling2, "inkling2_loop", "inkling2"},
        {Family::lfm3, "lfm3", "lfm3"},
        {Family::lfm2, "lfm2", {}}, // inspection only
        {Family::gemma4, "gemma4", "gemma4"},
    };
    if (type.ends_with("_text")) type.remove_suffix(5);
    for (auto f : families) if (type == f.config) return f;
    return {Family::unknown, "unknown", {}};
}

} // namespace mi
