#!/usr/bin/env bash
# Build and run the model-free scheduler checks in this directory.
#   bash tests/protocol/run.sh [out-dir] [seconds-per-stress-run]
# Needs g++ with C++20. The differential check also needs cargo, the server run needs clang++ (or CXX).
# Nothing in the checkout is modified.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="${1:-$repo/build/protocol}"
secs="${2:-10}"

bash "$here/build.sh" "$repo" "$out" plain

echo "== handoff protocol stress (pass: double_guest=0 violations=0, no STALL or LEAK)"
"$out/handoff_stress_plain" "$secs" 11
"$out/handoff_stress_plain" "$secs" 12 slow
"$out/handoff_stress_plain" "$secs" 13 plain

if grep -q "InferenceLock wait_for_inference" "$repo/src/server/server_state.hpp"; then
    echo "== waiters after the instance is retired (exit 0: gap present, exit 2: gap closed)"
    set +e
    "$out/park_reload_plain"
    echo "park_reload exit=$?"
    set -e
fi

echo "== snapshot ring retention model (a model of the retention rules, not a measurement)"
g++ -std=c++20 -O1 -Wall -Wextra -I"$repo/src/core" "$here/snapshot_ring_sim.cpp" -o "$out/snapshot_ring_sim"
"$out/snapshot_ring_sim" 6 2 60 6 2
"$out/snapshot_ring_sim" 6 2 60 0 1

if command -v cargo >/dev/null 2>&1; then
    echo "== C++ reference rules against the Rust policy library (pass: mismatches=0)"
    (cd "$repo" && CARGO_TARGET_DIR="$out/cargo" cargo build -q -p lunamica-policy --offline --locked)
    g++ -std=c++20 -O1 -fsanitize=undefined -fno-sanitize-recover=undefined -I"$repo/src/server" \
        "$here/ffi_fuzz.cpp" "$out/cargo/debug/liblunamica_policy.a" -o "$out/ffi_fuzz_debug" -lpthread -ldl
    "$out/ffi_fuzz_debug" "$secs" 3
fi
if command -v "${CXX:-clang++}" >/dev/null 2>&1; then
    echo "== whole server under concurrent clients (pass: server_stress: PASS)"
    bash "$here/build_server_stress.sh" "$repo" "$out" plain
    # The server logs every request to stderr.
    "$out/server_stress_plain" "$secs" 2> "$out/server_stress.log"
    "$out/server_stress_plain" "$secs" shorts=20 2>> "$out/server_stress.log"
fi
echo "protocol checks finished"
