#!/bin/bash
# Stock and experimental modes share the same model, PEFT, KV precision and context.
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
cli="$root/MacOS/lunamica"
backend="$root/MacOS/mometal"
usage() {
    echo 'Lunamica HT35 | isolated arm64 CLI | 939dcec'
    echo 'Start-HT35.command --check'
    echo 'Start-HT35.command {control|metal|shadow|split} MODEL_FOLDER PEFT_FOLDER [--documents]'
    echo 'No arguments opens the macOS folder chooser. Only 127.0.0.1:8089.'
}
check_package() {
    test "$(/usr/bin/uname -m)" = arm64
    /usr/bin/shasum -a 256 -c SHA256SUMS >/dev/null
    /usr/bin/codesign --verify --strict "$backend"
    /usr/bin/codesign --verify --strict "$cli"
    "$cli" --version
    "$backend" --version
    echo 'Lunamica HT35 | local research build 939dcec'
}
if [[ $# == 1 && "$1" == --help ]]; then usage; exit 0; fi
if [[ $# == 1 && "$1" == --check ]]; then check_package; exit 0; fi
if [[ $# == 0 ]]; then
    selection=$(/usr/bin/osascript -e 'set m to choose from list {"1   原有 GPU + ANE","2   新 GPU 分塊","3   專家比對，保留 GPU 答案","4   實際分流，答案可能改變"} with title "Lunamica HT35" with prompt "本機研究版，請選擇實驗模式。未接正式服務。"' -e 'if m is false then return ""' -e 'return first character of (item 1 of m)')
    case "$selection" in
        1) selected=control ;;
        2) selected=metal ;;
        3) selected=shadow ;;
        4) selected=split ;;
        *) exit 0 ;;
    esac
    folder=$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "請選取 Qwen4 Heretic 6/8-bit g64 模型資料夾")')
    peft=$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "請選取 v3.2 輸出層 PEFT 補丁資料夾")')
    set -- "$selected" "$folder" "$peft"
fi
if [[ $# -lt 3 || $# -gt 4 ]]; then usage; exit 2; fi
mode=$1
model=$2
adapter=$3
shift 3
if [[ $# -gt 0 && "$1" != "--documents" ]]; then usage; exit 2; fi
case "$mode" in
    control) ;;
    metal) set -- --ht35-tail --ht35-wide "$@" ;;
    shadow) set -- --ht35-tail --ht35-wide --ht35 shadow/256/32/36:106 "$@" ;;
    split)
        echo '注意，這個選項會採用 Core ML 實際算出的專家結果，回答可能改變。'
        set -- --ht35-tail --ht35-wide --ht35 split/256/32/36:106 "$@" ;;
    *) usage; exit 2 ;;
esac
check_package
echo "Lunamica HT35 · $mode · http://127.0.0.1:8089/v1 · Control-C 停止"
exec "$cli" local --model "$model" --adapter "$adapter" --mode ane --context 196608 --port 8089 "$@"
