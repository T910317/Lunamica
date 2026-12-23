#!/usr/bin/env bash
# Build the Linux-side checks against a Lunamica checkout.
#   bash tests/protocol/build.sh <repo-root> <out-dir> [tsan]
# Nothing in the checkout is modified. No model, Metal or Core ML is involved.
set -euo pipefail
repo="${1:?repo root}"
out="${2:?output dir}"
mode="${3:-plain}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out/gen"

# Verbatim source text of the scheduler pieces under test.
awk '/^struct NightShortWait \{/{on=1} /^\/\/ Track only tokenized text requests waiting/{on=0} on' \
    "$repo/src/server/server.cpp" > "$out/gen/extracted_scheduler.inc"
awk '/InferenceLock wait_for_inference\(\) \{/{on=1} on{print} on&&/^    \}/{exit}' \
    "$repo/src/server/server_state.hpp" > "$out/gen/extracted_wait.inc"
grep -q "bool night_handoff" "$out/gen/extracted_scheduler.inc"
grep -q "void park" "$out/gen/extracted_scheduler.inc"
# FORCE_PLAIN_LOCK=1: keep the scheduler text, but lock with a plain std::mutex.
# GCC 13's ThreadSanitizer does not see timed_mutex::try_lock_for() (pthread_mutex_clocklock),
# so a TSan run is only meaningful with the plain lock.
if [ ! -s "$out/gen/extracted_wait.inc" ] || [ "${FORCE_PLAIN_LOCK:-0}" = 1 ]; then
    # develop: a plain std::mutex and no wait_for_inference(). Same protocol, plain lock.
    cat > "$out/gen/extracted_wait.inc" <<'EOF'
    InferenceLock wait_for_inference() { return InferenceLock(infer_mtx); }
EOF
    develop_lock=1
fi

flags=(-std=c++20 -O1 -g -Wall -Wextra -I"$repo/src/server" -I"$repo/src/core" -I"$out/gen")
if [ "$mode" = tsan ]; then flags+=(-fsanitize=thread); fi
if [ "${develop_lock:-0}" = 1 ]; then flags+=(-DDEVELOP_LOCK); fi
g++ "${flags[@]}" "$here/handoff_stress.cpp" -o "$out/handoff_stress_$mode" -lpthread
g++ "${flags[@]}" "$here/park_reload.cpp" -o "$out/park_reload_$mode" -lpthread
echo "built $out/handoff_stress_$mode $out/park_reload_$mode"
