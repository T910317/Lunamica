#!/usr/bin/env bash
# Verification-only driver. Runs the model-free whole-server checks that need the macOS event loop.
#   bash tests/protocol/verify/mac_verify.sh <step>
# Steps: versions, build, control, stress <tag> <harness args...>, slots, handoff, ctest
# Each step exits non-zero when its expectation is not met. Also runs on Linux for a dry run.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
cd "$repo"
out="build/protocol-tsan"
logs="build/verify-logs"
mkdir -p "$logs"
bin="$out/server_stress_tsan"
step="${1:?step}"
shift || true

reports() { grep -c 'WARNING: ThreadSanitizer' "$1" 2>/dev/null || true; }
show_reports() {
    # Print the first report in full so a failure can be read from the job log.
    awk '/WARNING: ThreadSanitizer/{n++} n==1' "$1" | head -60
}

case "$step" in
versions)
    uname -a
    if command -v sw_vers >/dev/null 2>&1; then sw_vers; fi
    "${CXX:-clang++}" --version
    cargo --version
    python3 --version
    ;;
build)
    bash tests/protocol/build_server_stress.sh . "$out" tsan
    ;;
control)
    "$bin" 5 control > "$logs/control.out" 2> "$logs/control.err"
    code=$?
    tail -3 "$logs/control.out"
    n="$(reports "$logs/control.err")"
    echo "control: exit code $code, ThreadSanitizer reports $n (expected: 66 and at least 1)"
    [ "$code" = 66 ] && grep -q 'WARNING: ThreadSanitizer: data race' "$logs/control.err"
    ;;
stress)
    tag="${1:?tag}"
    shift
    echo "== server_stress_tsan $*"
    "$bin" "$@" > "$logs/$tag.out" 2> "$logs/$tag.err"
    code=$?
    tail -6 "$logs/$tag.out"
    n="$(reports "$logs/$tag.err")"
    echo "$tag: exit code $code, ThreadSanitizer reports $n (expected: 0 and 0)"
    if [ "$n" != 0 ]; then show_reports "$logs/$tag.err"; fi
    [ "$code" = 0 ] && [ "$n" = 0 ] && [ "$(tail -1 "$logs/$tag.out")" = "server_stress: PASS" ]
    ;;
slots)
    port="${1:-18441}"
    if [ "$(uname -s)" = Darwin ]; then
        # Linux routes all of 127.0.0.0/8 to loopback. macOS only has 127.0.0.1 until told otherwise.
        sudo ifconfig lo0 alias 127.0.0.2 up
        sudo ifconfig lo0 alias 127.0.0.3 up
    fi
    "$bin" 120 "port=$port" > "$logs/slots.out" 2> "$logs/slots.err" &
    server=$!
    fail=0
    python3 "$here/silent.py" "$port" stub 32 || fail=1
    python3 "$here/keepalive.py" "$port" stub || fail=1
    python3 "$here/churn.py" "$port" stub 40 20 || fail=1
    wait "$server"
    code=$?
    tail -6 "$logs/slots.out"
    n="$(reports "$logs/slots.err")"
    echo "slots: harness exit code $code, ThreadSanitizer reports $n, client scripts failed=$fail (expected: 0, 0, 0)"
    if [ "$n" != 0 ]; then show_reports "$logs/slots.err"; fi
    [ "$code" = 0 ] && [ "$n" = 0 ] && [ "$fail" = 0 ] && [ "$(tail -1 "$logs/slots.out")" = "server_stress: PASS" ]
    ;;
handoff)
    fail=0
    bash tests/protocol/build.sh . build/protocol plain || exit 1
    for args in "10 11" "10 12 slow" "10 13 plain"; do
        # shellcheck disable=SC2086
        build/protocol/handoff_stress_plain $args > "$logs/handoff_plain.out" 2>&1
        tail -1 "$logs/handoff_plain.out"
        tail -1 "$logs/handoff_plain.out" | grep -q 'double_guest=0 violations=0' || fail=1
        if grep -Eq 'STALL|LEAK' "$logs/handoff_plain.out"; then fail=1; fi
    done
    build/protocol/park_reload_plain > "$logs/park_reload.out" 2>&1
    park=$?
    tail -4 "$logs/park_reload.out"
    echo "park_reload: exit code $park (0: the gap of issue 23 is present, 2: both waiters were released)"
    if [ "$park" != 0 ] && [ "$park" != 2 ]; then fail=1; fi
    # GCC's ThreadSanitizer on Linux does not see timed_mutex::try_lock_for(). libc++ on macOS builds
    # timed_mutex from a mutex and a condition variable, so the real lock can be checked there.
    if [ "$(uname -s)" = Darwin ]; then
        bash tests/protocol/build.sh . build/protocol-hs tsan || exit 1
    else
        FORCE_PLAIN_LOCK=1 bash tests/protocol/build.sh . build/protocol-hs tsan || exit 1
    fi
    build/protocol-hs/handoff_stress_tsan 60 1 > "$logs/handoff_tsan.out" 2> "$logs/handoff_tsan.err"
    code=$?
    tail -2 "$logs/handoff_tsan.out"
    n="$(reports "$logs/handoff_tsan.err")"
    echo "handoff_stress_tsan: exit code $code, ThreadSanitizer reports $n (expected: 0 and 0)"
    if [ "$n" != 0 ]; then show_reports "$logs/handoff_tsan.err"; fi
    tail -1 "$logs/handoff_tsan.out" | grep -q 'double_guest=0 violations=0' || fail=1
    if grep -Eq 'STALL|LEAK' "$logs/handoff_tsan.out"; then fail=1; fi
    [ "$code" = 0 ] && [ "$n" = 0 ] && [ "$fail" = 0 ]
    ;;
ctest)
    # The lunamica_* tests that check-lunamica.sh runs and CI does not (issue 29, item 2), under the CI configuration.
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON || exit 1
    cmake --build build -j"$(sysctl -n hw.ncpu)" || exit 1
    fail=0
    ctest --test-dir build --output-on-failure --no-tests=error -R '^lunamica_' || fail=1
    build/lunamica --version || fail=1
    build/test_lunamica || fail=1
    build/test_luna_layout || fail=1
    [ "$fail" = 0 ]
    ;;
*)
    echo "unknown step: $step" >&2
    exit 64
    ;;
esac
