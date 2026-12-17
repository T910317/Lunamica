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
- 要回退，先停止這個程序，沿用同一模型、補丁、窗口和連接埠，改選 `--mode gpu`，或選 `--mode baseline` 一併停用研究排程和快速核心。三種模式均以 KV16 執行，關閉草稿、推測解碼與中段重跑。模型資料夾與補丁無須還原。
- 使用 `local` 時，啟動器會重設繼承的研究環境變數。需要手動控制實驗旗標時仍可用原本的 `serve` 介面。

## 驗證

先執行 `bash scripts/check-lunamica.sh build`。在有可用 Metal 與 Core ML 的測試主機上，執行 `bash scripts/check-ht-ane.sh build`。其中 `tests/ht01/local_launch.py` 以兩層合成權重檢查中文及空白路徑、連接埠衝突、補丁開關、首次建置、快取命中、損壞重建及回退。固定輸出只證明路徑與數值標記正確。實際效能及品質限制見[實驗紀錄](../research/tenfold/README.md)。
