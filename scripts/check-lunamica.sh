#!/usr/bin/env bash
# Model-free native checks. No model is downloaded or launched.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-build}"
bash scripts/check-portable.sh
cmake -S . -B "$output" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DLUNAMICA_RUST=ON
cmake --build "$output" --parallel "${JOBS:-4}" --target lunamica test_lunamica test_luna_layout test_host_core test_host_speculation test_v2_invariants test_model_catalog test_gemma4_tokenizer test_gemma4_requests
ctest --test-dir "$output" --output-on-failure --no-tests=error -R '^(test_host_core|test_host_speculation|test_v2_invariants|python_syntax|lunamica_.*)$'
"$output/lunamica" --version
"$output/test_lunamica"
"$output/test_luna_layout"
