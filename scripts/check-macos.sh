#!/usr/bin/env bash
# Swift 6 tests. Optionally run synthetic local inference from the unpacked release.
set -euo pipefail
umask 077
if (( $# > 2 )); then echo 'usage: bash scripts/check-macos.sh [work-directory] [path/to/Lunamica.app]' >&2; exit 2; fi
mkdir -p "${1:-artifacts/client-tests}"
work=$(cd "${1:-artifacts/client-tests}" && pwd -P)
app=""
if (( $# == 2 )); then app=$(cd "$2" && pwd -P); fi
cd "$(dirname "$0")/.."
swift=(xcrun swiftc -swift-version 6 -target arm64-apple-macosx15.0 -warnings-as-errors
       -module-cache-path "$work/modules" -file-prefix-map "$PWD=."
       -parse-as-library -O -whole-module-optimization macos/App/LocalAPI.swift macos/App/Runtime.swift)
for name in Offline ClientProbe; do
    "${swift[@]}" "macos/Tests/$name.swift" -o "$work/$name"
done
"$work/Offline"
if [[ -n "$app" ]]; then
    codesign --verify --deep --strict "$app"
    python3 -B macos/Tests/Packaged.py "$app" "$work/ClientProbe"
fi
