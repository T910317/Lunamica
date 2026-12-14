# 實驗日誌

## 建立前

[研究摘要](../docs/research/README.md) 記錄多路快取、推測解碼、GPU 與 ANE 活動、冷暖分離、短題時間、工具錯誤與長文反例。十組原生補丁經各自 SHA-256 核對、重播、比對 src 及 shaders。

## 0.1.0-alpha

- 原版、v5b 及最早的 Rust 整合提交分別從 Git bundle 乾淨建置。Rust 測量版本為 eddff5ab89e38da75c1294a47c62c167852f641b。
- 原生全量建置與指定的免權重測試分開執行。測試包含 5 項 Rust 測例、66,162 組純量 ABI 條件、1,080 組原生回呼和分段組合。模擬測試沒有載入模型。
- 另編譯 LUNAMICA_RUST=OFF 的對照版本，核對未連入四個 Rust 策略符號。上游基準另行建置。
- 真機 A/B/C 使用同一組 4-bit 模型、草稿與 ANE 套件，詳見研究頁。這一輪沒有把 v8 的歷史 dual8 成績當成 Rust 版實測。
- 三組各 155 筆取值全部通過。每組五筆繁中樣本皆達長度上限，另列速度。五輪數據、SHA 和重算方法見 [研究頁](../docs/research/README.md)。
- 2026-12-13 隔離測試後恢復原服務，前後模型清單相同。正式服務就緒、生成標題、工具名稱與參數、Responses 及跨機回讀均通過。測試監聽已關閉。原始服務記錄只保存在實驗環境。
- 卸載背景 8B 後依原順序重跑 15 次，三組共 465 筆取值全對，另有 15 筆限長生成。再次核對正式服務復原。兩組結果都由免模型測試重算。見[重測數據](../docs/research/abc-unloaded/summary.json)。

## 混合精度前置檢查（issue #3）

- 新增 `scripts/quant_audit.py`：只讀標頭的逐張量精度盤點，拒絕不完整 scales/biases 與不支援分組，標出載入器會悄悄重量化的 `mlp.shared_expert_gate`（8-bit → Q4）。說明見 [混合精度載入前檢查](../docs/mixed-precision-audit.md)。
- 9 項合成標頭測試在雲端 Linux 通過，涵蓋 6-bit 專家 + 8-bit 共享專家與輸出層 + BF16 投影的組合。沒有下載或讀取任何權重，也沒有在 Mac 實測。
