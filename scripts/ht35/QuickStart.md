# Lunamica HT35　·　Apple Silicon 研究版

**核心版本 939dcecd7906eba5c5a3dfef5dc164d87a2c9ce2**　｜　2026-12-20

這是從 v0.2.0-alpha.1 分出的本機研究版。執行 `--version` 會顯示基底版本。請以這個資料夾內的 `manifest.json`、啟動器和 `MacOS/mometal --version` 確認 HT35。保留既有版本，請勿覆蓋或改接正式服務。

## 先準備

- Apple Silicon、macOS 15 以上。實機環境為 M4 Max，128 GiB，macOS 27.3。沒有在所有 Apple Silicon 機型上驗收。
- 本機的 Qwen4-35B-A3B Heretic 原生 MLX 混合 6/8-bit g64 目錄，以及對應的 v3.2 輸出層 PEFT 目錄。選取資料夾而非單個權重檔。分開核對下表的 SHA-256。
- 未附模型、補丁、預編譯的模型權重或下載器。請保留足夠統一記憶體和快取空間。第一次建立投影可能花數分鐘，模型衍生的檔案會寫在本機使用者的 `~/Library/Caches/Lunamica`，請勿分享這些檔案。
- 這個本機組建使用臨時簽章，沒有 Apple 公證。請核對下載的檔案與來源，若受到 macOS 限制，請遵循自己的裝置管理政策。完整保留 MacOS 和 Resources 兩個資料夾。

| 檔案 | 驗收版本摘要 |
|---|---|
| 模型 config.json | `70182ac9da41758b6c5f9bddbc75b56cc93c143e5b3ec808d83bbd09a21c7408` |
| 模型 tokenizer.json | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |
| 補丁 adapter_model.safetensors | `44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7` |

## 在本機試用

解壓後雙擊 **Start-HT35.command**。在選單中選擇模式，接著依序選模型資料夾和補丁目錄。關閉其他會占用同一埠的測試前，請先確認該程序屬於自己。啟動器不會停止其他服務。預設只聆聽本機 `http://127.0.0.1:8089/v1`，模型名稱 `lunamica-qwen4`。開始前先用合成資料，避免其他應用同時派送工作。

| 選項 | 用途 |
|---|---|
| 1　control | 保留原有 GPU + ANE 長文投影及共享專家，作為同版基準。 |
| 2　metal | 建議先試。與選項 1 相同，再開啟 GPU 短尾分塊和相鄰輸出共用輸入。 |
| 3　shadow | 另算第 36 層第 106 號專家，回覆仍用 GPU 的結果。日誌會記錄比較量與誤差。 |
| 4　split | 僅供研究。對符合條件的同一專家採用 Core ML 結果，其他專家與放不下的整組維持 GPU。可能改變回答或發生預測錯誤。 |

**停止和回退**　在啟動視窗按 Control-C 停止本次程序。重新開啟並選 1 即可回到同版原路徑。要完全回退就使用先前保留的軟體，不必換權重、移除補丁或更動路由。遇到錯誤請丟棄當次輸出並停止該次研究程序，不要自動重試或轉送正式工作。

## 終端機

在解壓資料夾內，設定 MODEL、PEFT 為各自資料夾路徑。下列指令一次執行一行，啟動後需先停止才能改選另一模式。

```bash
./Start-HT35.command --check
./Start-HT35.command metal "$MODEL" "$PEFT"
./Start-HT35.command control "$MODEL" "$PEFT" --documents
./Start-HT35.command shadow "$MODEL" "$PEFT"
./Start-HT35.command split "$MODEL" "$PEFT"
./MacOS/lunamica local --help
```

四種模式都啟用原有長文 ANE 支援、192K 總上限、KV16 和同一補丁。可加 `--documents` 開啟四份單輪查表快照。短提示未必觸發 ANE。分流需核對 `written`、`block_mask` 和 `batch_done`，只看到 ready 不算。多層研究須明示 `--ht35-proj-workers`，建議先用 1。僅這項設定下，獨立終端程序在已取消且仍持有未完成寫入、超過 30 秒寬限時會自行退出 124。

請保留 `NOTICE.md`、`LICENSE` 和 `LICENSES/MoMetal-MIT.txt`。
