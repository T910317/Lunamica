#!/usr/bin/env bash
# Standalone HT01 component checks on Apple Silicon. No weights, engine or network.
# Usage: bash scripts/check-ht01.sh [artifact-directory]
# HT01_SOURCE_DIR may point to a separate integrated checkout.
set -euo pipefail
umask 077
if (( $# > 1 )); then
    echo 'usage: check-ht01.sh [artifact-directory]' >&2
    exit 2
fi
source_dir=$(cd "${HT01_SOURCE_DIR:-$(dirname "$0")/..}" && pwd -P)
artifacts=${1:-"$source_dir/build-ht-smoke"}
mkdir -p "$artifacts"
artifacts=$(cd "$artifacts" && pwd -P)
run=$(mktemp -d "$artifacts/run.XXXXXXXX")
printf 'HT01 synthetic component tests\nsource: %s\noutput: %s\n' "$source_dir" "$run"
cd "$run"
# The embedding test writes under build-ht, PLE creates tables in the CWD,
# and the MoE/HC/PLE tests use the runtime Metal shader source fallback.
mkdir build-ht tmp
export TMPDIR="$run/tmp/" MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$source_dir/shaders"
src=$source_dir/src
qwen=$src/models/qwen4
tests=$source_dir/tests
cxx=${CXX:-/usr/bin/clang++}
base=(-std=c++20 -O2 -Wall -Wextra -Werror -I"$src" -I"$src/core" -I"$qwen" -I"$source_dir/shaders")
objc=("${base[@]}" -fobjc-arc)
link=(-framework Foundation -framework Metal)
stage=setup
trap 'printf "HT01 failed during %s (line %d)\n" "$stage" "$LINENO" >&2' ERR
stage=host_checks
test -f "$tests/ht01/layout.cpp"
for check in "$tests"/ht01/*.cpp; do
    stage=$(basename "$check" .cpp)
    "$cxx" "${base[@]}" "$check" -o "host-$stage"
    "./host-$stage"
    printf 'PASS %s\n' "$stage"
done
stage=embedding
"$cxx" "${objc[@]}" -c "$src/core/safetensors.mm" -o safetensors.o
"$cxx" "${objc[@]}" "$tests/ht_embed.mm" safetensors.o "${link[@]}" -o ht_embed
./ht_embed
stage=branches
"$cxx" "${objc[@]}" "$tests/ht_branches.mm" "${link[@]}" -o ht_branches
./ht_branches
stage=optional_pipeline_fallback
"$cxx" "${objc[@]}" "$tests/ht_pipeline_fallback.mm" "${link[@]}" -o ht_pipeline_fallback
./ht_pipeline_fallback
stage=q8_prefill
"$cxx" "${objc[@]}" "$tests/ht_q8_prefill.mm" "${link[@]}" -o ht_q8_prefill
./ht_q8_prefill
stage=q8_decode
"$cxx" "${objc[@]}" "$tests/ht_q8_decode.mm" "${link[@]}" -o ht_q8_decode
./ht_q8_decode
stage=gdn_decode
"$cxx" "${objc[@]}" "$tests/ht_gdn_decode.mm" "${link[@]}" -o ht_gdn_decode
./ht_gdn_decode
stage=metal_ctx
"$cxx" "${objc[@]}" -c "$src/core/metal_ctx.mm" -o metal_ctx.o
common=(metal_ctx.o safetensors.o "${link[@]}")
if [[ -n "${HT01_TEST_PEFT:-}" ]]; then
    stage=output_adapter
    "$cxx" "${objc[@]}" -DHT_OUTPUT_STANDALONE "$tests/ht_output_adapter.mm" "${common[@]}" -o ht_output_adapter
    ./ht_output_adapter "$HT01_TEST_PEFT"
fi
stage=hyperconnections
"$cxx" "${objc[@]}" -DHT_HC_STANDALONE "$tests/ht_hc_bf16.mm" "$qwen/qwen4_hc.mm" "${common[@]}" -o ht_hc_bf16
./ht_hc_bf16
LUNAMICA_HC_TILE=1 ./ht_hc_bf16
stage=hyperconnections_comparison
"$cxx" "${objc[@]}" -DHT_HC_STANDALONE "$tests/ht_hc_compare.mm" "$qwen/qwen4_hc.mm" "${common[@]}" -o ht_hc_compare
./ht_hc_compare
stage=hyperconnections_registers
./ht_hc_compare --fast
stage=ple
"$cxx" "${objc[@]}" -DHT_PLE_STANDALONE "$tests/ht_ple_native.mm" "$qwen/qwen4_ple.mm" "${common[@]}" -o ht_ple_native
./ht_ple_native
stage=moe
"$cxx" "${objc[@]}" "$tests/ht_moe.mm" "${common[@]}" -o ht_moe
./ht_moe
stage=moe_full_dimensions
./ht_moe --full
stage=moe_mixed_tile
"$cxx" "${objc[@]}" "$tests/ht_moe_compare.mm" "${common[@]}" -o ht_moe_compare
./ht_moe_compare
./ht_moe_compare --full
echo 'PASS HT01 synthetic CPU and Metal component tests (no model loaded)'
