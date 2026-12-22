#pragma once

#include <string_view>

namespace mi {

// One rule for CLI, embedded and single-connection servers. Two configured origins admit any website:
// "*" matches every page, and "null" is what a sandboxed frame, a data: URL or a file:// page sends,
// so a page only has to wrap itself in one to match. HTTP trims optional whitespace, so padded
// values count as well. Serving either one requires an API key.
constexpr bool cors_requires_key(std::string_view origin, std::string_view key) {
    const auto first = origin.find_first_not_of(" \t");
    if (first == std::string_view::npos) return false;
    const auto value = origin.substr(first, origin.find_last_not_of(" \t") - first + 1);
    return (value == "*" || value == "null") && key.find_first_not_of(" \t") == std::string_view::npos;
}

} // namespace mi
