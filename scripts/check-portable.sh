#!/usr/bin/env bash
# The model-free checks that need no Mac: Rust formatting, lints and tests, trace replays and the Python
# tests. check-lunamica.sh runs this first, and CI runs it on Linux. No model is downloaded or launched.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
for trace in benchmarks/lunamica/traces/*.trace ; do
    cargo run -q -p lunamica-sim --locked --offline -- "$trace" --json > /dev/null
done
python3 -m unittest discover -s benchmarks/lunamica
python3 -B -m unittest discover -s scripts -p 'test_*.py'
for sample in docs/research/abc*/ ; do
    python3 benchmarks/lunamica/report.py "$sample" | diff -u "$sample/summary.json" -
done
