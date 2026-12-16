# GGUF 轉換第一階段　唯讀預檢

對應 issue #4。這個工具只讀檔頭、中繼資料和張量表，檢查檔案結構並估算轉換成本。它不開啟推理服務、不讀取權重值，也不建立目錄或輸出檔。轉換器尚未實作。

## 用法

```bash
python3 scripts/gguf_preflight.py ~/models/xxx-00001-of-00003.gguf --out ~/models/xxx-lunamica
python3 scripts/gguf_preflight.py model.gguf --json
```

- 結束碼 0 和 `ok=true` 表示通過本階段檢查。結束碼 2 表示有阻擋項，原因列在 `blockers`。兩種結果都會標明 `conversion_verified=false`，尚未驗證實際轉檔或載入。
- `lunamica_model_type` 只給候選值。依 [runtime.mm](../src/core/runtime.mm) 的載入分支，先列 `qwen35` → `qwen3_5`、`lfm3` → `lfm3`。單憑 `qwen35moe`、`qwen4moe` 或 `qwen4exp` 無法判定與 `qwen4_moe` 的相容性，會保留可讀的格式和估算並阻擋。各架構還需要核對張量名稱、層數、形狀與實際計算方式。
- `--out` 只指定檢查位置。工具會查最近存在的上層目錄的剩餘空間，擋下非目錄路徑、失效連結與已有 `.safetensors` 的輸出目錄。省略時用來源所在目錄估算空間。

## 檢查範圍

1. 支援小端序 GGUF v2、v3。對齊預設為 32 bytes，指定值須為至少 8 的 2 次方。檢查重複鍵、字串和陣列長度、必要欄位型別。單一需解碼的字串上限為 16 MiB，巢狀陣列尚未支援。詞表及合併規則只計數，不在記憶體展開。
2. 分片可指定任一片。檔名 `-00001-of-00003.gguf` 從 1 起算，`split.no` 從 0 起算。依 [GGUF 寫入器](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_writer.py) 的格式，每片都要核對 `split.no`、`split.count` 和 `split.tensors.count`。首片可以只有中繼資料，後續分片可省略模型與詞表欄位。若重複提供模型名、架構、模型種類或分詞器名稱，會核對是否與首片一致。
3. 檢查張量表非空、跨片名稱唯一、1 至 4 維且各維為正。依 [GGML 讀取器](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp) 要求每列寬度 `ne[0]` 整除來源區塊大小，並依表順序核對資料位移、對齊和檔尾。例子是 Q4_0 的形狀 `[16, 2]` 雖有 32 個元素，每列仍不足一個 32 元區塊。
4. 檢查分詞器名稱、詞表、特殊 token ID 範圍，以及可選的 scores 和 token_type 長度。此階段要求 gpt2 分詞器有非空的 merges。缺少 EOS、聊天模板或使用另一種分詞器會列為提醒。欄位定義見 [GGUF 規格](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)。

## 格式、精度與空間估算

[Qwen4 載入器](../src/models/qwen4/qwen4_load.mm) 的主矩陣採 MLX 4 位仿射量化，每 64 個元素一組。預檢用這個配置估算至少二維、名稱以 `.weight` 結尾且不含 `norm`、列寬可整除 64 的張量。每組包含 32 bytes 的權重，加上 BF16 尺度與偏移各 2 bytes。其他張量暫估為 BF16。若量化權重矩陣列寬不合 64 元分組、來源格式未知或無法推算目標格式，會阻擋。缺片、表格不完整或格式無法估算時，完整產物和峰值欄位為 `null`。

| 預估路線 | 適用條件 | 精度 |
|---|---|---|
| `copy` | BF16 維持 BF16 | 預估可保留原值 |
| `cast`、`dequant` | 其他浮點或量化值轉成 BF16 | 可能捨入 |
| `quant` | 浮點矩陣量化為 4 位 | 有損 |
| `requant` | 量化矩陣先解量化，再轉為 4 位 | 可能增加量化誤差 |

同一來源格式可有多條路線，報告會標為 `mixed`。`formats` 的 `bytes` 是來源張量資料量，不含填補位元組，`lossy_bytes` 只統計可能損失精度的部分。Q4_0 和 Q4_1 使用 32 元分組，兩組尺度可能不同。NVFP4 的 64 元區塊採多個子尺度。即使位元數相同，也不能直接保證無損重排。實作直接讀取的 Metal 核心和評估其他分組大小留待後續階段。

- `output_bytes` 加總各張量的估計輸出量。`required_disk_bytes` 另預留最大一張輸出張量的暫存空間。
- `peak_ram_bytes` 假設一次只展開一張張量，逐張計算「元素數 × 4 bytes 的 FP32 暫存 + 該張量輸出量」再取最大值。`peak_tensor` 記錄峰值來源，`largest_tensor` 記錄元素最多的張量，兩者可能不同。
- 估算未計入檔頭、分詞器檔案、來源快取、程式本身及額外工作區。特殊層、路由器、專家排列、視覺與草稿模組仍待逐項核對。沒有檢查權重內容、校驗碼、分詞結果或生成品質。

## 免權重回歸

```bash
python3 -B -m unittest discover -s scripts -p 'test_gguf_preflight.py'
```

測試使用合成檔。後續仍需以實際模型驗證轉換、載入、詞表和聊天模板、數值誤差、峰值 RAM、swap、SSD 寫入量及品質。
