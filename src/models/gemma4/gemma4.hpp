#pragma once
#include "../../core/runtime.hpp"

namespace mi {

// Built only with LUNAMICA_MLX_ROOT. No Python, network or external model code.
std::unique_ptr<Model> load_gemma4(const ModelLoadConfig& config);

} // namespace mi
