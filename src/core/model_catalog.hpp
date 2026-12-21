#pragma once

#include "json.hpp"
#include <string>
#include <vector>

namespace mi {

// Read metadata only. A candidate still requires backend and output validation.
Json inspect_model_catalog(const std::string& dir);

// Throws before local ANE/tokenizer setup on incompatible metadata. Returns
// true for the mixed path. Only the loader can verify weights and output PEFT.
bool validate_local_config(const Json& cfg, bool needs_mixed);

// Use the same tensor checks for declared mixed exports before compiling ANE packs.
void validate_local_model(const std::string& directory, const Json& cfg, bool needs_mixed);

// Sorted direct-child filenames for the base weights. This does not validate their contents.
std::vector<std::string> catalog_shards(const std::string& dir);

} // namespace mi
