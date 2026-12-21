#pragma once

#include <string_view>

namespace mi {

// One rule for CLI, embedded and single-connection servers. HTTP trims
// optional whitespace, so an origin containing a padded star is also public.
constexpr bool cors_requires_key(std::string_view origin, std::string_view key) {
    const auto first = origin.find_first_not_of(" \t");
    return first != std::string_view::npos && origin[first] == '*' &&
           first == origin.find_last_not_of(" \t") &&
           key.find_first_not_of(" \t") == std::string_view::npos;
}

} // namespace mi
