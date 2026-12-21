# 本機啟動與回退

在 Apple Silicon Mac 使用原生 Qwen4 MoE 的 MLX 資料夾。先在本機備妥權重與 tokenizer。只有使用相容的 6/8-bit 混合模型時才可選擇輸出層 PEFT。啟動器不會下載或重寫權重。

```sh
./build/lunamica local --model "$MODEL" --adapter "$PEFT" --mode gpu
```

- `MODEL` 是含有 `config.json`、`tokenizer.json` 和 safetensors 權重的模型目錄。標準 4-bit 使用 GPU，省略整個 `--adapter "$PEFT"` 選項。
- `PEFT` 是含有 `adapter_config.json` 和 `adapter_model.safetensors` 的相容輸出層補丁目錄。選錯檔案時會中止，請勿任意混用其他底座的補丁。
- 預設 `--context 32768`，也可選 65536、131072、196608，輸入和輸出合用。預設 `--port 8089`，可改用 1024 到 65535 的空閒連接埠。
- 服務僅監聽 `127.0.0.1`，請在可信任的本機使用。查詢 `/v1/models`，再以 `lunamica-qwen4` 呼叫 `/v1/chat/completions`。回傳工具要求時需由呼叫端自行判斷是否執行。離開時按 Ctrl+C。
- `--mode ane` 是實驗選項，要求混合 6/8-bit、group size 64、相容補丁及 KV16。第一次會在 `~/Library/Caches/Lunamica` 的專屬子目錄建立 Core ML 投影。每次使用前先驗證，失效時重建。權重路徑變更會使用不同目錄。使用者自行指定的傳統 `serve --ane-models` 目錄仍按原有驗證規則處理。
- `--documents` 啟用短答查表快照。只適用於可核對的文字前綴。最多四個文件槽位，實際數目還受上下文、已有的 KV 和記憶體限制。遇到不同文件、工具、改文或容量不足時可能重算。適合將單一文件與末尾問題合為一則使用者訊息，每次只替換問題，輸出上限設為 24 token。此選項可搭配 `gpu` 或 `ane`。
- 要回退，先停止這個程序，移除 `--documents` 並沿用同一模型、補丁、上下文和連接埠，改選 `--mode gpu`，或選 `--mode baseline` 一併停用研究排程和快速核心。三種模式均以 KV16 執行，關閉草稿、推測解碼與中段重跑。模型資料夾與補丁無須還原。
- 使用 `local` 時，啟動器會重設繼承的研究環境變數。需要手動控制實驗旗標時仍可用原本的 `serve` 介面。

## 異常狀態

用 `GET /health` 區分可用（HTTP 200）與已退役（HTTP 503、`status=reload_required`）。已退役的服務拒絕後續推理和預熱，需要重載。新的 HTTP 錯誤和已送出標頭的串流錯誤以 `error.message` 開頭的 `reload_required:` 識別。外部客戶端應先檢查錯誤事件，再處理串流結尾。正在執行的請求若遇程序停止，也可能只收到連線中斷，請勿無條件自動重送工具。

每次雙塊或三塊協同運算開始前便開始計時，涵蓋建立 Metal 工作、排隊、執行和回呼。單批超過 120 秒會標記退役。整份長文可執行許多批。只有帶有本機 ANE 啟動標記、程序號及回環服務參數均吻合的獨立後端，在退役後再過 30 秒仍卡住時才結束自身（退出碼 125）。App 與終端機共用這個後端。直接嵌入的用戶端需自行監督工作程序。原有 HT35 有界佇列的獨立退出碼 124 另計。時間是軟體期限，不能保證在作業系統失去回應時準時結束。

## 驗證

先執行 `bash scripts/check-lunamica.sh build`。在有可用 Metal 與 Core ML 的測試主機上，執行 `bash scripts/check-ht-ane.sh build`。其中 `tests/ht01/local_launch.py` 以兩層合成權重檢查中文及空白路徑、連接埠衝突、補丁開關、首次建置、快取命中、損壞重建及回退。固定輸出只證明路徑與數值標記正確。實際效能及品質限制見[本版驗收](../research/alpha1/README.md)及[早期實驗紀錄](../research/tenfold/README.md)。
