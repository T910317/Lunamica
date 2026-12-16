# 混合精度載入前檢查

對應 issue #3 第一階段。工具只讀 MLX 模型的設定、分片索引與 safetensors 標頭，並從檔案大小核對資料範圍。它不讀權重值、不改檔，也不會把混合精度模型重新量化。

```bash
python3 scripts/quant_audit.py /path/to/mlx-model
python3 scripts/quant_audit.py /path/to/mlx-model --all
```

結束碼 0 表示本次盤點中，至少一筆主模型權重通過，且沒有格式錯誤、阻擋項或需要重新量化的權重。結束碼 2 表示無法確認。預設輸出統計、錯誤和阻擋項，`--all` 加列所有權重。

## 如何解讀結果

`profile=qwen4-affine-q4-g64` 指這條開發分支的 Qwen4 文字載入器。欄位 `loadable_without_precision_loss` 只說明已盤點權重的儲存精度能否沿用。實驗分支可以支援不同精度，需在對應程式版本獨立驗證。

| 狀態 | 判定 |
|---|---|
| `supported` | 符合本規格，包括 Q4 g64、允許的密集資料，以及載入時展開成 BF16 的 Q4／Q8 路由。展開仍可能有 BF16 捨入。 |
| `requantized` | 8-bit `mlp.shared_expert_gate` 會被重新打包成 Q4，列為阻擋。 |
| `unsupported` | 權重儲存方式與這條路徑不合，例如一般投影為 6／8-bit，或需要 Q4 的投影存成了 BF16。 |
| `out_of_scope` | 視覺與 MTP 模組另行載入。計入盤點，不作文字權重的支援證明。 |

GPU Q4 路徑要求 BF16 的 scales 與 biases。CPU 的詞嵌入和 PLE 查表可以使用 BF16、F16 或 F32，仍須是二維 Q4。路由專家使用三維矩陣，共享專家使用二維矩陣。共享專家閘門只能有一列。參考 [Qwen4 載入流程](../src/models/qwen4/qwen4_load.mm)、[MoE](../src/models/qwen4/qwen4_moe.mm) 與 [CPU 查表](../src/core/safetensors.mm)。

## 盤點範圍與限制

- 有 `model.safetensors.index.json` 時，使用 `weight_map` 列出的同目錄分片，雙向核對鍵名與檔名。無索引時列舉同目錄的 safetensors，略過名稱含 `mtp` 的檔案。沒有分片索引時，無法判定是否漏掉一個完整分片。
- 優先讀取 `quantization`，缺少時再讀 `quantization_config`。支援正整數 `bits`、`group_size`、`mode=affine` 和逐層覆寫。`false` 表示該層不量化。拒絕未知覆寫、空清單、重複鍵、錯誤型別、形狀或偏移、缺少 scales／biases 以及不一致的封裝寬度。
- 只盤點 `.weight` 和相應的尺度、偏移。已知模組會額外核對原生載入器的型別與維度限制。未知模組僅做通用儲存格式檢查。每一層是否齊全、各層尺寸是否符合模型架構、數值誤差和推理效能都需要另外實測。
- C++ 伺服器尚未自動呼叫此工具。測試使用合成標頭與稀疏檔，可用 `python3 -m unittest discover -s scripts -p test_quant_audit.py` 重跑。
