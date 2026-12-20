#pragma once

#include "json.hpp"
#include <string>
#include <vector>

namespace mi {

// Read metadata only. A candidate still requires backend and output validation.
Json inspect_model_catalog(const std::string& dir);

// Sorted direct-child filenames for the base weights. This does not validate their contents.
std::vector<std::string> catalog_shards(const std::string& dir);

} // namespace mi
