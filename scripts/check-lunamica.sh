#!/usr/bin/env bash
# Model-free native checks. No model is downloaded or launched.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-build}"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
for trace in benchmarks/lunamica/traces/*.trace ; do
    cargo run -q -p lunamica-sim --locked --offline -- "$trace" --json > /dev/null
done
python3 -m unittest discover -s benchmarks/lunamica
python3 -B -m unittest discover -s scripts -p 'test_*.py'
# Write each report to a file first. A sandbox may not let diff read from a pipe.
reports="$(mktemp -d "${TMPDIR:-/tmp}/lunamica-reports.XXXXXXXX")"
trap 'rm -rf -- "$reports"' EXIT
for sample in docs/research/abc*/ ; do
    report="$(mktemp "$reports/report.XXXXXXXX")"
    python3 benchmarks/lunamica/report.py "$sample" > "$report"
    diff -u "$sample/summary.json" "$report"
done
cmake -S . -B "$output" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DLUNAMICA_RUST=ON
cmake --build "$output" --parallel "${JOBS:-4}" --target lunamica test_lunamica test_luna_layout test_host_core test_host_speculation test_v2_invariants
ctest --test-dir "$output" --output-on-failure --no-tests=error -R '^(test_host_core|test_host_speculation|test_v2_invariants|python_syntax|lunamica_.*)$'
"$output/lunamica" --version
"$output/test_lunamica"
"$output/test_luna_layout"
