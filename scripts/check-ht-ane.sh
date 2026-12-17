#!/usr/bin/env bash
# Explicit opt-in Apple Silicon regression. Synthetic data only. No external model, no download.
# Run after bash scripts/check-lunamica.sh build. A temporary server listens on loopback.
set -euo pipefail
umask 077
if (( $# > 1 )); then echo 'usage: bash scripts/check-ht-ane.sh [build-directory]' >&2; exit 2; fi
cd "$(dirname "$0")/.."
build=$(cd "${1:-build}" && pwd -P)
test -x "$build/mometal" && test -x "$build/lunamica"
export PYTHONDONTWRITEBYTECODE=1 MOMETAL_NO_BINARCHIVE=1
python3 -B tests/ht01/ane_linear.py "$build"
python3 -B -m unittest discover -s tests/ht01 -p test_mini_ane.py
/usr/bin/clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core \
    -Isrc/models/qwen4 -Ishaders tests/ht_moe_shared.mm "$build/libmometal_runtime.a" \
    "$build/libmometal_host.a" -flto=thin -mmacosx-version-min=15.0 -framework Metal \
    -framework Foundation -o "$build/ht_moe_shared"
MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders" "$build/ht_moe_shared"
python3 -B tests/ht01/ane_event.py "$build"
python3 -B tests/ht01/mini_ane.py "$build/mometal" --extended
python3 -B tests/ht01/mini_ane.py "$build/mometal" --routing --extended --dump
python3 -B tests/ht01/ane_document.py "$build/lunamica"
for test in ane_pair ane_docset ane_parents ane_continuation ane_wave local_launch; do
    python3 -B "tests/ht01/$test.py" "$build/lunamica"
done
python3 -B docs/research/tenfold/verify_trace.py
echo 'PASS synthetic dispatch, output adapter, shared experts, cancellation and document reuse'
