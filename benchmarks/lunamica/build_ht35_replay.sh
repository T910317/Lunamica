#!/usr/bin/env bash
# Run after bash scripts/check-lunamica.sh build on the same revision.
set -euo pipefail
cd "$(dirname "$0")/../.."
build="${1:-build}"
test -f "$build/libmometal_models.a"
libs=("$build/libmometal_models.a" "$build/libmometal_runtime.a" "$build/libmometal_host.a")
if [[ -f "$build/cargo/release/liblunamica_policy.a" ]]; then
    libs+=("$build/cargo/release/liblunamica_policy.a")
fi
/usr/bin/clang++ -std=c++20 -O3 -fno-math-errno -Wall -Wextra -Werror -flto=thin \
    -mmacosx-version-min=15.0 -Isrc -Isrc/core -Isrc/ane -Isrc/models/qwen4 -Isrc/spec -Ishaders \
    benchmarks/lunamica/ht35_replay.cpp "${libs[@]}" "$build/libmometal_embedded_shaders.a" \
    -framework Foundation -framework Metal -framework CoreFoundation -framework CoreGraphics \
    -framework ImageIO -framework CoreML -framework CoreVideo -framework IOSurface \
    -Wl,-dead_strip -o "$build/ht35_replay"
"$build/ht35_replay" --self-test
