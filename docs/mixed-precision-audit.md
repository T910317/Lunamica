# 混合精度載入前檢查

對應 issue #3 的第一項。`scripts/quant_audit.py` 只讀 MLX 模型目錄的 `config.json` 和 safetensors 標頭，不讀權重、不改檔、不重量化。

```bash
python3 scripts/quant_audit.py /path/to/mlx-model          # 只列阻擋項
python3 scripts/quant_audit.py /path/to/mlx-model --all    # 列出每張量
```

輸出每個量化權重的位元數、分組大小、邏輯形狀、scales 型別，是否跨 32 位元字讀取，以及目前原生載入器的處理方式：

- `supported`：以原精度載入。目前只有 Q4 g64、BF16/F16/F32 密集權重，以及會解量化成 BF16 的 `mlp.gate` 路由（4 或 8 bit）。
- `requantized`：載入器會改變精度。目前 8-bit `mlp.shared_expert_gate` 會被重打包成 Q4，混合精度模式不得沿用。
- `unsupported`：6-bit、8-bit 一般投影、非 64 的分組等尚無 kernel。

缺 scales 或 biases、寬度對不上、scales 與 biases 型別或形狀不一致、非 affine 模式、找不到權重的 scales、對不到張量的逐層設定，都列為錯誤並指出鍵名與形狀。任何錯誤或非 `supported` 項目都以結束碼 2 退出。

限制：這是載入前的離線檢查。C++ 載入器尚未呼叫它，6-bit 與 8-bit kernel、誤差對照、效能量測都要在 Mac 上另做。測試只用合成標頭，不代表模型實測。
