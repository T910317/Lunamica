# v0.2.0-alpha.1

本版提供 [Mac App](../macos/QuickStart.txt)、[本機 CLI](../docs/development/local.md)、可關閉的長文 Core ML 分工與四份文件查表快照。程式、效能及品質的驗收範圍見[本版紀錄](../docs/research/alpha1/README.md)。正式路由、未完成的其他排程支線、網頁後台和重跑中段層均不在這次發版範圍。

## v0.1.0-alpha 歷史

Lunamica 已建立為獨立的公開研究 Fork。Rust 主導啟動設定和四個執行時決策，C++ 原生後端持有模型與快取。基準 profile 為 v5b，dual8 是可關閉的研究選項。新程式採 PolyForm Noncommercial 1.0.0，上游原始碼保留 MIT。

[建置與測試](../README.md) · [實驗數據](../docs/research/README.md) · [交接](HANDOFF.md) · [後續工作](NEXT_STEPS.md)

## 開發版整合進度（2026-12-17）

本機 `develop` 已整合 [HT33](../docs/research/ht33/README.md) 及其承接的 HT01～HT32。原生混合 6/8-bit 和 v3.2 輸出層修正已有隔離測試。各加速選項保持原設定。研究紀錄包含失敗案例，保留紀錄不會啟用相應功能。

[本次驗證與排除項目](EXPERIMENT_LOG.md#開發線整合紀錄) 說明本機檢查範圍。HT33 排程支線及後續快照實驗仍獨立。此整合未發布新版，沒有改動正式推理路由。正式多租戶隔離、長時間壓力測試、1M 長文品質與完整工具相容性仍待驗收。
