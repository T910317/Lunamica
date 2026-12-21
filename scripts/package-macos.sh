#!/usr/bin/env bash
# Build and verify an arm64 macOS distribution. No publishing or model access.
set -euo pipefail
umask 022
cd "$(dirname "$0")/.."
root=$(pwd -P)
if (( $# > 1 )); then echo 'usage: bash scripts/package-macos.sh [output-directory]' >&2; exit 2; fi
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo 'Build natively on an Apple Silicon Mac.' >&2
    exit 2
fi
export MACOSX_DEPLOYMENT_TARGET=15.0
export COPYFILE_DISABLE=1
version=$(plutil -extract LunamicaVersion raw macos/Info.plist)
[[ "$version" == 0.2.0-beta.1 ]]
name="Lunamica-v$version-macos-arm64"
out="${1:-artifacts}"
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
stage=$(mktemp -d "$out/package.XXXXXXXX")
build="$out/portable"
folder="$stage/Lunamica"
app="$folder/Lunamica.app"
bin="$app/Contents/MacOS"
resources="$app/Contents/Resources"
mkdir -p "$bin" "$resources"/{shaders,LICENSES} "$stage/Lunamica.iconset" "$build/swift"
commit=$(git rev-parse --verify HEAD)
if [[ -n $(git status --porcelain --untracked-files=normal) ]]; then
    commit="$commit-dirty"
    echo 'Development build. Local changes detected.' >&2
fi
# Encoded flags preserve spaces and non-ASCII source paths.
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$root=."$'\x1f'"--remap-path-prefix=$build=./build"$'\x1f'"--remap-path-prefix=$HOME=./user"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DLUNAMICA_PORTABLE=ON -DLUNAMICA_RUST=ON -DLUNAMICA_MLX_ROOT:PATH=
cmake --build "$build" --parallel "${JOBS:-4}" --target lunamica
[[ $("$build/lunamica" --version) == "Lunamica $version" ]]
install -m 755 "$build/lunamica" "$build/mometal" "$bin/"
swift=(xcrun swiftc -swift-version 6 -target arm64-apple-macosx15.0 -warnings-as-errors
       -module-cache-path "$build/swift" -file-prefix-map "$root=." -O -whole-module-optimization)
"${swift[@]}" -parse-as-library macos/App/*.swift -o "$bin/LunamicaApp"
"${swift[@]}" macos/Icon.swift -o "$build/render-icon"
"$build/render-icon" "$stage/Lunamica.iconset"
iconutil -c icns "$stage/Lunamica.iconset" -o "$resources/Lunamica.icns"
install -m 644 macos/Info.plist "$app/Contents/"
plutil -lint "$app/Contents/Info.plist"
install -m 644 LICENSE NOTICE.md macos/QuickStart.txt "$resources/"
install -m 644 LICENSES/MoMetal-MIT.txt "$resources/LICENSES/"
install -m 644 macos/QuickStart.txt "$folder/"
printf 'Lunamica %s\nGit %s\nmacOS 15+ arm64\n' "$version" "$commit" > "$resources/Build.txt"
# Copy only tracked shader source and headers. Never include local caches or weights.
while IFS= read -r -d '' source; do
    case "$source" in
        shaders/*.metal|shaders/*.h)
            mkdir -p "$resources/$(dirname "$source")"
            install -m 644 "$source" "$resources/$source"
            ;;
        *) echo "Unexpected shader asset $source" >&2; exit 1 ;;
    esac
done < <(git ls-files -z shaders)
test -s "$resources/shaders/m4_matmul.metal"
# The Mach-O linker can retain absolute archive paths in debug symbols.
# Remove them before signing. Check raw bytes as strings may skip the symbol table.
xcrun strip -S "$bin/mometal"
for exe in "$bin"/{mometal,lunamica,LunamicaApp}; do
    python3 - "$exe" <<'CHECK_BINARY'
from pathlib import Path
import sys
data = Path(sys.argv[1]).read_bytes()
if any(b"/" + part + b"/" in data for part in (b"Users", b"Volumes", b"private/var/folders")):
    raise SystemExit("Private build path found in executable")
CHECK_BINARY
    [[ $(lipo -archs "$exe") == arm64 ]]
    xcrun vtool -show-build "$exe" | grep -E 'minos 15\.0(\.0)?$'
    otool -L "$exe" | tail -n +2 > "$stage/$(basename "$exe").libraries"
    if grep -Ev '^[[:space:]]*(/System/Library/|/usr/lib/|@rpath/libswift)' "$stage/$(basename "$exe").libraries"; then
        echo 'Unexpected runtime dependency' >&2
        exit 1
    fi
    LC_ALL=C strings -a "$exe" > "$stage/executable-strings"
    if LC_ALL=C grep -E '/Users/|/Volumes/|/private/var/folders/' "$stage/executable-strings" > "$stage/private-paths"; then
        echo "Review build paths in $stage/private-paths before distribution." >&2
        exit 1
    fi
done
for nested in mometal lunamica; do
    codesign --force --sign - --timestamp=none "$bin/$nested"
done
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=2 "$app"
test -z "$(find "$folder" -type l -print)"
ditto -c -k --norsrc --keepParent "$folder" "$stage/$name.zip"
mkdir "$stage/verify"
ditto -x -k "$stage/$name.zip" "$stage/verify"
copy="$stage/verify/Lunamica/Lunamica.app"
codesign --verify --deep --strict "$copy"
diff -r "$folder" "$stage/verify/Lunamica"
[[ $("$copy/Contents/MacOS/lunamica" --version) == "Lunamica $version" ]]
(cd "$stage" && shasum -a 256 "$name.zip" > "$name.zip.sha256" && shasum -a 256 -c "$name.zip.sha256")
echo "Verified $stage/$name.zip"
