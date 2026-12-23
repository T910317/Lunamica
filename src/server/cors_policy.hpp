#pragma once

#include <string_view>

namespace mi {

// One rule for CLI, embedded and single-connection servers. HTTP trims
// optional whitespace, so an origin containing a padded star is also public.
// "null" is public too: any site can send Origin: null from a sandboxed
// iframe or a data: page, so allowing it lets every web page read answers.
constexpr bool cors_requires_key(std::string_view origin, std::string_view key) {
    const auto first = origin.find_first_not_of(" \t");
    if (first == std::string_view::npos) return false;
    const std::string_view trimmed = origin.substr(first, origin.find_last_not_of(" \t") - first + 1);
    return (trimmed == "*" || trimmed == "null") &&
           key.find_first_not_of(" \t") == std::string_view::npos;
}

} // namespace mi
