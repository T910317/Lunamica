# 開發與版本管理

穩定分支為 main，整合分支為 develop。最初的 v0.1.0-alpha 屬實驗版。已驗收的開發提交可快轉到 main，將版本標籤指向同一個 SHA。修正使用後續提交，已公開的標籤和歷史保持不變。這是專案工作約定，未要求或假設 GitHub 有強制分支保護。

| 分支 | 用途 |
|---|---|
| feat / fix | 小範圍功能及修復 |
| research / experiment | 研究路線與可關閉的試作 |
| upstream-sync | 核對來源和整合上游，不直接推到上游 |

[桌面程式打包與驗收](macos.md) · [本機啟動及回退](local.md) · [和 OpenAI 相容端點的差異](api-compat.md) · [v0.2.0-alpha.1 實測](../research/alpha1/README.md)

## 驗收順序

- 先以乾淨 clone 執行 `bash scripts/check-lunamica.sh`。測 Rust、C ABI、實際回呼分段、合成資料評分與上游主機測試。這些步驟不需權重。CI 組態在 [.github](../../.github/workflows/ci.yml)，本機通過和 GitHub Actions 實際執行分開記錄。
- `python3 scripts/check-patches.py` 核對十組來源。單分支 clone 須先依 [上游說明](../../UPSTREAM.md) 抓取試驗分支。
- 真機測試用相同模型與草稿交錯至少五輪。啟動與載入、冷讀、重播、不同尾碼、單路和整批分開統計。P95/P99 需附樣本數。遺漏、錯答、混語、誤命中、逾時和中斷都保留。
- 從新 clone 重建候選、核對 Rust 符號、實機比對、獨立複核、檢查授權與發布範圍。各測試須對應完整 Git SHA。若後續只改文件，列出測量時的程式版本和最終標籤的差異。
