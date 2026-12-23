#!/usr/bin/env bash
# Verification-only driver. Runs the model-free whole-server checks that need the macOS event loop.
#   bash tests/protocol/verify/mac_verify.sh <step>
# Steps: versions, build, build-plain, build-probe, build-base <checkout>, control, stress <tag> <harness args...>,
#        slots, compare <rounds> <harness args...>, sleeps, lock-order,
#        trace <tag> <tsan|plain|probe-tsan|probe-plain|fixed-tsan|fixed-plain> <harness args...>,
#        build-fixed, lock-order-fixed, hunt <rounds> <harness args...>, handoff, ctest
# MAC_VERIFY_NO_SAMPLE=1 keeps trace from sampling the process, which pauses it for about two seconds.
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
build-plain)
    bash tests/protocol/build_server_stress.sh . "$repo/build/protocol-plain" plain
    ;;
build-probe)
    # Issue 44 only: the server source with issue44_probe.patch applied, which adds one trace line per request.
    # The patch changes no behaviour. It is applied to this checkout, so run this step after the unpatched builds.
    git apply tests/protocol/verify/issue44_probe.patch
    bash tests/protocol/build_server_stress.sh . "$repo/build/protocol-probe" tsan
    bash tests/protocol/build_server_stress.sh . "$repo/build/protocol-probe" plain
    git apply -R tests/protocol/verify/issue44_probe.patch
    ;;
lock-order)
    # Issue 44: the mutex alone, with no server code. Eight threads wait with lock(), sixteen poll with
    # try_lock_for(), each turn holds the lock for 30 ms. Reports only.
    "${CXX:-clang++}" -std=c++20 -O1 tests/protocol/verify/lock_order.cpp -o "$logs/lock_order"
    "$logs/lock_order" 30 30 8 16 500
    "$logs/lock_order" 30 30 8 16 5000
    "$logs/lock_order" 30 30 24 0 500
    "$logs/lock_order" 30 30 0 24 500
    ;;
build-fixed)
    # Issue 44: the proposed fix (issue44_fix.patch) together with the probe. Reverted after the build.
    git apply tests/protocol/verify/issue44_fix.patch
    git apply tests/protocol/verify/issue44_probe.patch
    bash tests/protocol/build_server_stress.sh . "$repo/build/protocol-fixed" tsan
    bash tests/protocol/build_server_stress.sh . "$repo/build/protocol-fixed" plain
    "${CXX:-clang++}" -std=c++20 -O1 -DTURN_MUTEX -I src/server tests/protocol/verify/lock_order.cpp -o "$logs/lock_order_fixed"
    git apply -R tests/protocol/verify/issue44_probe.patch
    git apply -R tests/protocol/verify/issue44_fix.patch
    ;;
lock-order-fixed)
    # The same measurement as lock-order, on the arrival-ordered mutex of the proposed fix. Run build-fixed first.
    "$logs/lock_order_fixed" 30 30 8 16 500
    ;;
sleeps)
    # The stub model simulates work with usleep. How long do those sleeps really take here?
    cat > "$logs/sleeps.cpp" <<'EOF2'
#include <chrono>
#include <cstdio>
#include <unistd.h>
int main() {
    for (int micros : {400, 1500}) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) ::usleep(micros);
        const double took = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::printf("usleep(%d) took %.0f microseconds on average\n", micros, took / 1000);
    }
}
EOF2
    "${CXX:-clang++}" -std=c++20 -O1 "$logs/sleeps.cpp" -o "$logs/sleeps"
    "$logs/sleeps"
    ;;
trace)
    # One round with the server's own scheduling traces on, and a look at where its threads are after 45 seconds.
    # Reports only.
    tag="trace-${1:?tag}"
    kind="${2:?tsan, plain, probe-tsan or probe-plain}"
    shift 2
    case "$kind" in
    tsan) program="$bin" ;;
    plain) program="build/protocol-plain/server_stress_plain" ;;
    probe-tsan) program="build/protocol-probe/server_stress_tsan" ;;
    probe-plain) program="build/protocol-probe/server_stress_plain" ;;
    fixed-tsan) program="build/protocol-fixed/server_stress_tsan" ;;
    fixed-plain) program="build/protocol-fixed/server_stress_plain" ;;
    *) echo "unknown build: $kind" >&2; exit 2 ;;
    esac
    echo "== $kind build: $*"
    LUNAMICA_TURN_TRACE=1 MM_NIGHT_TRACE=1 "$program" "$@" > "$logs/$tag.out" 2> "$logs/$tag.err" &
    pid=$!
    if [ "$(uname -s)" = Darwin ] && [ -z "${MAC_VERIFY_NO_SAMPLE:-}" ]; then
        sleep 45
        sample "$pid" 2 -file "$logs/$tag.sample.txt" > /dev/null 2>&1 || sudo sample "$pid" 2 -file "$logs/$tag.sample.txt" > /dev/null 2>&1 || echo "sample failed"
    fi
    wait "$pid"
    echo "exit code $?"
    cat "$logs/$tag.out"
    echo "== turn traces ($(grep -c '^\[turn-trace\]' "$logs/$tag.err" || true) lines)"
    grep -E '^\[(turn-trace|probe44)\]' "$logs/$tag.err" || true
    echo "== other scheduling traces, counted"
    grep -vE '^\[(turn-trace|probe44)\]' "$logs/$tag.err" | grep '^\[' | sed -E 's/[0-9]+(\.[0-9]+)?/N/g' | cut -c1-70 | sort | uniq -c | sort -rn | head -30
    echo "== ThreadSanitizer reports: $(reports "$logs/$tag.err")"
    # A count alone cannot be acted on. Print what was reported.
    if [ "$(reports "$logs/$tag.err")" != 0 ]; then
        awk '/WARNING: ThreadSanitizer/{on=1} on' "$logs/$tag.err" | grep -vE '^\[(turn-trace|probe44)\]' | cut -c1-260 | head -260
    fi
    if [ -s "$logs/$tag.sample.txt" ]; then
        echo "== threads after 45 seconds (call graph, first 900 lines)"
        awk '/^Call graph:/{on=1} /^Total number in stack/{on=0} on' "$logs/$tag.sample.txt" | cut -c1-240 | head -900
    fi
    ;;
hunt)
    # A rare ThreadSanitizer report: the unfixed and the fixed build side by side, several times, so that the
    # machine is busier than in trace. Prints every report in full. Run build-probe and build-fixed first.
    rounds="${1:?rounds}"
    shift
    round=1
    while [ "$round" -le "$rounds" ]; do
        for kind in probe fixed; do
            (
                LUNAMICA_TURN_TRACE=1 MM_NIGHT_TRACE=1 "build/protocol-$kind/server_stress_tsan" "$@" \
                    > "$logs/hunt-$kind-$round.out" 2> "$logs/hunt-$kind-$round.err"
                code=$?
                echo "round $round $kind: exit code $code, ThreadSanitizer reports $(reports "$logs/hunt-$kind-$round.err"), $(grep 'server_stress:' "$logs/hunt-$kind-$round.out"), $(grep 'requests,' "$logs/hunt-$kind-$round.out" | sed 's/^ *//')"
            ) &
        done
        wait
        for kind in probe fixed; do
            if [ "$(reports "$logs/hunt-$kind-$round.err")" != 0 ]; then
                echo "== reports, round $round $kind"
                awk '/WARNING: ThreadSanitizer/{on=1} on' "$logs/hunt-$kind-$round.err" | grep -vE '^\[' | cut -c1-260 | head -300
            fi
        done
        round=$((round + 1))
    done
    ;;
build-base)
    # The same client program against the server sources of another checkout, for a with/without comparison.
    # An absolute output directory: the build script runs cargo from inside the other checkout.
    bash tests/protocol/build_server_stress.sh "${1:?checkout}" "$repo/$out-base" tsan
    ;;
compare)
    # Alternates the base build and this branch's build. Reports only; a difference is for a person to read.
    rounds="${1:?rounds}"
    shift
    summary=""
    round=1
    while [ "$round" -le "$rounds" ]; do
        for side in base branch; do
            if [ "$side" = base ]; then program="$out-base/server_stress_tsan"; else program="$bin"; fi
            tag="compare-$side-$round"
            echo "== round $round, $side: server_stress_tsan $*"
            "$program" "$@" > "$logs/$tag.out" 2> "$logs/$tag.err"
            code=$?
            cat "$logs/$tag.out"
            n="$(reports "$logs/$tag.err")"
            if [ "$n" != 0 ]; then show_reports "$logs/$tag.err"; fi
            failed="$(grep -c '^ *[0-9]*  FAIL' "$logs/$tag.out" || true)"
            line="round $round $side: exit code $code, ThreadSanitizer reports $n, failing kinds $failed, $(grep 'requests,' "$logs/$tag.out" | sed 's/^ *//')"
            echo "$line"
            summary="$summary$line
"
        done
        round=$((round + 1))
    done
    echo "== summary"
    printf '%s' "$summary"
    ;;
control)
    "$bin" 5 control > "$logs/control.out" 2> "$logs/control.err"
    code=$?
    tail -3 "$logs/control.out"
    n="$(reports "$logs/control.err")"
    # ThreadSanitizer leaves with its own exit code 66 on Linux. On macOS it aborts by default, which a shell
    # reports as 134.
    echo "control: exit code $code, ThreadSanitizer reports $n (expected: 66 or 134, and at least 1)"
    show_reports "$logs/control.err" | head -24
    { [ "$code" = 66 ] || [ "$code" = 134 ]; } && grep -q 'WARNING: ThreadSanitizer: data race' "$logs/control.err"
    ;;
stress)
    tag="${1:?tag}"
    shift
    echo "== server_stress_tsan $*"
    "$bin" "$@" > "$logs/$tag.out" 2> "$logs/$tag.err"
    code=$?
    cat "$logs/$tag.out"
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
    cat "$logs/slots.out"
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
