#!/usr/bin/env bash
# Build server_stress: the five host sources as they are, plus a stub model.
#   bash tests/protocol/build_server_stress.sh <repo-root> <out-dir> [plain|tsan]
# Uses clang++ unless CXX is set. With cargo it links the Rust policy library and defines
# LUNAMICA_RUST, as the shipped build does; without cargo it uses the C++ reference rules.
# Nothing in the checkout is modified. No model, Metal or Core ML is involved.
set -euo pipefail
repo="${1:?repo root}"
out="${2:?output dir}"
mode="${3:-plain}"
here="$(cd "$(dirname "$0")" && pwd)"
cxx="${CXX:-clang++}"
mkdir -p "$out/gen" "$out/obj-$mode"

flags=(-std=c++20 -O1 -g)
for dir in src src/cli src/core src/ane src/server src/models src/models/qwen4 src/models/qwen38 \
           src/models/inkling2 src/models/lfm3 src/spec src/blocks src/text shaders; do
    flags+=(-I"$repo/$dir")
done
if [ "$mode" = tsan ]; then flags+=(-fsanitize=thread); fi
if [ "$(uname -s)" != Darwin ]; then
    # The host sources target macOS. On Linux, supply the one missing header and the BSD stat names.
    mkdir -p "$out/gen/sys"
    cat > "$out/gen/sys/sysctl.h" <<'EOF'
#pragma once
#include <cstddef>
inline int sysctlbyname(const char*, void*, size_t*, void*, size_t) { return -1; }
EOF
    flags+=(-I"$out/gen" -Dst_mtimespec=st_mtim -Dst_ctimespec=st_ctim)
fi

libs=(-lpthread)
if command -v cargo >/dev/null 2>&1; then
    (cd "$repo" && CARGO_TARGET_DIR="$out/cargo" cargo build -q -p lunamica-policy --offline --locked)
    flags+=(-DLUNAMICA_RUST=1)
    libs=("$out/cargo/debug/liblunamica_policy.a" -lpthread -ldl)
    policy="Rust policy library"
else
    policy="C++ reference rules (no cargo)"
fi

objects=()
pids=()
for source in "$here/server_stress.cpp" "$repo/src/server/server.cpp" "$repo/src/text/chat_templates.cpp" \
              "$repo/src/text/tokenizer.cpp" "$repo/src/core/sampler.cpp" "$repo/src/core/model_catalog.cpp"; do
    object="$out/obj-$mode/$(basename "$source" .cpp).o"
    "$cxx" "${flags[@]}" -c "$source" -o "$object" &
    pids+=($!)
    objects+=("$object")
done
for pid in "${pids[@]}"; do wait "$pid"; done
link=()
if [ "$mode" = tsan ]; then link+=(-fsanitize=thread); fi
# The bash that ships with macOS (3.2) treats an empty array as unset under set -u.
"$cxx" ${link[@]+"${link[@]}"} "${objects[@]}" "${libs[@]}" -o "$out/server_stress_$mode"
echo "built $out/server_stress_$mode ($policy)"
