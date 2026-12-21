#!/bin/bash
# Opt-in regression on synthetic tensors only. No network, downloads or user weights.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [ "$#" -gt 1 ]; then echo 'usage: bash scripts/check-ht35.sh [build-directory]' >&2;exit 2;fi
b=$(cd "${1:-build}" && pwd -P)
test -x "$b/mometal"
test -x "$b/lunamica"
export PYTHONDONTWRITEBYTECODE=1
src=benchmarks/lunamica
# A relative module cache also handles source roots containing spaces.
cache=$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1]))' "$b/swift-module-cache")
python3 -B tests/ht35_placement.py
python3 -B -m unittest discover -s "$src" -p 'test_ht35_replay.py'
bash "$src/build_ht35_replay.sh" "$b"
for target in policy finish; do
    /usr/bin/clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc/models/qwen4 \
        "tests/ht35_$target.cpp" -o "$b/ht35_$target"
    "$b/ht35_$target"
done
swiftc -module-cache-path "$cache" -parse-as-library \
    -target arm64-apple-macosx15.0 -D HT35_OFFLINE_TEST \
    "$src/ht35_compute.swift" "$src/ht35_compute_offline.swift" -o "$b/ht35_offline"
"$b/ht35_offline"
swiftc -module-cache-path "$cache" -parse-as-library \
    -target arm64-apple-macosx15.0 -O "$src/ht35_compute.swift" -o "$b/ht35_compute"
python3 -B "$src/ht35_compute_check.py" "$b/ht35_compute"
python3 -B tests/ht35_projection.py
python3 -B tests/local_projections.py
python3 -B tests/ht35_pack.py "$b"
export MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders"
for surface in memory iosurface; do
    more=()
    if [[ $surface == iosurface ]]; then
        more=(-DHT35_IOSURFACE_TEST=1 -framework CoreML -framework CoreVideo -framework IOSurface)
    fi
    /usr/bin/clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core \
        -Isrc/models/qwen4 -Ishaders tests/ht35_route.mm "$b/libmometal_runtime.a" \
        "$b/libmometal_host.a" -flto=thin -mmacosx-version-min=15.0 -framework Metal \
        -framework Foundation ${more[@]+"${more[@]}"} -o "$b/ht35_route"
    LUNAMICA_HT35_TAIL=0 LUNAMICA_HT35_WIDE=0 "$b/ht35_route"
    LUNAMICA_HT35_TAIL=1 LUNAMICA_HT35_WIDE=1 "$b/ht35_route"
done
python3 -B tests/ht35_finish.py --metal "$b/mometal"
python3 -B tests/ht35_finish.py --metal "$b/mometal" --gpu-shared
echo 'PASS HT35 model-free and synthetic device checks'
