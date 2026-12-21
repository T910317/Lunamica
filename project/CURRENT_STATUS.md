# Lunamica 開發狀態

## v0.2.0-beta.1 候選

[本機候選範圍](../docs/development/beta1.md)以 Alpha.2 為對照。App 優先支援 Qwen4 原版 4-bit 及混合 6/8-bit 加輸出層補丁。新增啟動前檢查、容量提示、串流錯誤分類與中斷後重試。HT36 模型辨識已整合，Gemma 文字與自動裝置分配不在 App 的支援清單。持續負載曾出現 Metal 逾時。長時間使用先選 GPU，協同加速維持實驗狀態。以下保留研究歷史。

<!-- ht36-loader -->
## 第二階段

[模型載入器與 Gemma 4 E2B](../docs/research/ht36-loader/README.md) 已有共用家族辨識、唯讀 `inspect`、實驗性 MLX C++ 純文字執行與可選單步排程。預設不連 MLX。僅支援測過的匯出格式，未授權自動載入、正式導流或自動 NPU 分配。

## 第一階段

本分支以 [HT36 跨模型實測](../docs/research/ht36/README.md) 為準。可下載的版本仍為 v0.2.0-alpha.2，支援範圍維持 Qwen4 MoE。小模型尚未通過品質和工具驗收，沒有開啟自動 NPU。

## 前一階段 HT35

<!-- ht35 -->
**當時目標為 HT35。** 在 M4 Max 以同一組原生 Heretic 6/8-bit、v3.2 PEFT、KV16、192K 上限，驗證哪些 MoE 工作分配給 GPU、Core ML 後能縮短實際等待，且不損及工具、程式、繁中與長文品質。38K 冷讀 4,000 token/s、首字 9.5 秒，滿窗測例 55 秒，解碼 120 token/s 為研究目標，尚未達成。

[HT35 報告](../docs/research/ht35/README.md) · [驗算及回退](../docs/research/ht35/protocol.md)

核心測試版本 `939dcecd7906eba5c5a3dfef5dc164d87a2c9ce2`。只建議隔離試用 `--ht35-tail --ht35-wide`。同版八輪 38K 配對中位提升 7.58%。獨立啟用路由專家分流的額外增速未達門檻。保留所有原有預設及 HT34 的獨立狀態，不在這次混入快照淘汰策略。

## 公開基底 v0.2.0-alpha.1

本版提供 [Mac App](../macos/QuickStart.txt)、[本機 CLI](../docs/development/local.md)、可關閉的長文 Core ML 分工與四份文件查表快照。程式、效能及品質的驗收範圍見[本版紀錄](../docs/research/alpha1/README.md)。正式路由、未完成的其他排程支線、網頁後台和重跑中段層均不在這次發版範圍。

## v0.1.0-alpha 歷史

Lunamica 已建立為獨立的公開研究 Fork。Rust 主導啟動設定和四個執行時決策，C++ 原生後端持有模型與快取。基準 profile 為 v5b，dual8 是可關閉的研究選項。新程式採 PolyForm Noncommercial 1.0.0，上游原始碼保留 MIT。

[建置與測試](../README.md) · [實驗數據](../docs/research/README.md) · [交接](HANDOFF.md) · [後續工作](NEXT_STEPS.md)

## 開發版整合進度（2026-12-17）

本機 `develop` 已整合 [HT33](../docs/research/ht33/README.md) 及其承接的 HT01～HT32。原生混合 6/8-bit 和 v3.2 輸出層修正已有隔離測試。各加速選項保持原設定。研究紀錄包含失敗案例，保留紀錄不會啟用相應功能。

[本次驗證與排除項目](EXPERIMENT_LOG.md#開發線整合紀錄) 說明本機檢查範圍。HT33 排程支線及後續快照實驗仍獨立。此整合未發布新版，沒有改動正式推理路由。正式多租戶隔離、長時間壓力測試、1M 長文品質與完整工具相容性仍待驗收。
