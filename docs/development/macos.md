# macOS 桌面程式

使用 App 請先讀[快速開始](../../macos/QuickStart.txt)。要自行打包，請在 Apple Silicon 上使用含 macOS 15 或以上 SDK 的 Swift 6 工具鏈、CMake 3.24 以上、Rust 及專案建置工具。確切下限以根目錄 CMake 和 Cargo 設定為準。原始碼建置與試驗需有開發工具。使用已編譯的 ZIP 時不必安裝這些工具。

## 從乾淨的 Git 工作目錄驗證

```sh
bash scripts/check-lunamica.sh build
python3 -B scripts/check-patches.py
bash scripts/check-ht-ane.sh build
bash scripts/package-macos.sh
```

最後一行會列出本輪 ZIP 的完整位置。在同一部 Mac 的圖形登入階段內，把 `ZIP` 設為該位置，再執行下列檢查。保留路徑的雙引號，避免空白影響解壓縮。

```sh
: "${ZIP:?請將 ZIP 設為上一步的完整路徑}"
( cd "$(dirname "$ZIP")" && shasum -a 256 -c "$(basename "$ZIP").sha256" )
work="$(mktemp -d)"
ditto -x -k "$ZIP" "$work"
app="$work/Lunamica/Lunamica.app"
codesign --verify --deep --strict "$app"
"$app/Contents/MacOS/lunamica" --version
bash scripts/check-macos.sh "$work/client" "$app"
```

- 打包腳本會建立新目錄，將兩個命令列工具、SwiftUI 前端、Metal 原始碼、授權和建置資訊放進 App，再檢查架構、最低系統、簽章、動態依賴和解壓縮結果。發佈前核對 `Contents/Resources/Build.txt` 的 SHA 與 Git 標籤。公開版不應有未提交變更。
- 不傳 App 路徑時，`check-macos.sh` 只編譯測試工具並執行離線 Swift 測試。傳入後使用臨時合成模型、獨立目錄及回環連線，測試命令列啟動和 App 使用的 Swift 用戶端。完整測試需要可用的 Metal、Core ML 和可綁定的本機連接埠。請依序執行，以免硬體競爭干擾計時。
- 使用者只需保留解壓縮後的整個 App。不要把內部執行檔和 Metal 檔分開移動。命令列也能直接呼叫 `"$app/Contents/MacOS/lunamica" local --help`，詳見[共用設定](local.md)。
- 這個腳本使用 ad hoc 簽章。檢查成功代表檔案符合本機簽章，無法證明發佈者身分或首次下載必然能啟動。對外測試時另用乾淨的 Mac 和瀏覽器下載，記錄系統版本、首次開啟提示、裝置記憶體和機型，見 [Apple 支援](https://support.apple.com/zh-tw/guide/mac-help/mh40616/mac)。

## 手動驗收

1. 使用空閒的本機埠。先用 GPU、32K，選取相容權重。初始化完成後送出訊息，確認串流、取消和下一輪回覆。
2. 已有相容的混合 6/8-bit g64 和補丁時，停止後選 GPU + NPU，確認初次建置、重啟和快取重用。對同一份長文件換題，改動答案再問。檔案或補丁不符時應明確報錯。
3. 以純 GPU 基準重啟，核對同一模型、同一補丁與上下文。結束 App 後檢查該子程序及監聽埠是否釋放。不要停止其他服務。
4. 分開記錄合成測試、實際模型、圖形介面、系統首次開啟與正式使用端。若要接入其他程式，獨立驗收工具名稱、參數、語言輸出和長對話。
