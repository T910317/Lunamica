# Lunamica v0.2.0-beta.1 試用範圍

讓每個人都玩得起 Local AI。這一版先讓使用者在啟動前看懂模型需求、在回答中斷時知道該怎麼處理。候選包以 Apple Silicon、macOS 15 以上為建置目標。模型與輸出層補丁由使用者自備。

## 選擇權重

| 模型 | App 可以用的設定 | 限制 |
|---|---|---|
| Qwen4-35B-A3B 原版 MLX affine 4-bit g64 | GPU、純 GPU 基準 | 不套混合精度補丁 |
| Qwen4-35B-A3B Heretic MLX affine 混合 6/8-bit g64 | GPU、純 GPU 基準，可選 GPU + NPU | 專家 6-bit，詞嵌入及獨立輸出層 8-bit。實驗分工需相容的 v3.2 輸出補丁 |
| 同系列純 6-bit、純 8-bit 或 GGUF | 不支援 | 不能只改設定檔的位元數 |
| Gemma 4 E2B BF16 | 只供獨立研究建置測文字 | 需指定 MLX 函式庫，未隨 App 散布 |
| 其他架構或量化 | 只列出已知資訊 | 可辨識家族不代表 App 能推理 |

解壓後可從 App 選資料夾，也能在解壓出的 Lunamica 資料夾內唯讀檢查。把 MODEL 指向自己的模型目錄。

```sh
./Lunamica.app/Contents/MacOS/lunamica inspect "$MODEL"
```

`local_candidate` 列出初步符合本機版的張量配置。空值代表沒有確認符合的組合。研究檢查也會核對目錄中的額外權重。本機混合載入以索引列出的分片為準。舊版未標量化的 4-bit 匯出仍可由 GPU 載入器核實。`status` 也會包含研究後端，`load_approved` 和 `automatic` 不會因檢查而開啟。實際啟動時還會檢查權重、補丁和資源。

## 啟動與回退

1. 先選 GPU、32K，不開實驗選項。預設只監聽本機。可用 `GET /v1/models` 核對實際模型入口，以 `POST /v1/chat/completions` 傳送一般或串流請求。這是 API 子集，使用前應以自己需要的工具格式驗證。
2. 權重分片加上一份滿窗 KV16 的估算達到實體記憶體九成時會提醒。這是提醒門檻。程式、運算暫存、系統、長文快照與 Core ML 另占空間。以 10 層完整注意力、2 個 KV 頭、每頭 256 個元素計，32K 的 K 與 V 約 640 MiB，192K 約 3.75 GiB。
3. 有相容的混合精度模型及補丁才選 GPU + NPU。建立投影包的時間與回答時間分開。確認派工或建立 Core ML 包都不能推出硬體利用率。HT35 分塊仍需手動開啟。
4. 需要多次查表時才開文件快照。重複文件、變更提問和多路共用前綴的命中條件不同。輸入短、文件有改或狀態已淘汰時會重算。模型鎖仍共用。
5. 停止回答後，可複製已收到的片段。被中斷的那一輪不會送回模型。程式會保留正在輸入的新草稿。長對話不會自動刪掉最早的訊息以迎合上限。
6. 需要關閉實驗時選純 GPU 基準，保持模型、補丁與 KV16。更新前退出原版、分開保留兩個 App。若需退回，退出新版再打開舊版，核對選擇的模型和補丁。不要共用連接埠同時啟動兩版。

## 長文運算失去回應

先前的候選在持續負載中出現過一次 Metal 逾時。請見[實驗日誌](../../project/EXPERIMENT_LOG.md)。GPU + NPU 仍需手動開啟。請勿用單次首字加速推估長時間服務的可靠性。

收到「需重載」時，請先保留回答片段，按「用純 GPU 基準重啟」。若引擎已退出，按「回到純 GPU 基準」再按「啟動引擎」。App 不會自行重送那一題。若請求含工具，請先核對副作用。命令列的狀態、等待上限和回退方式見[本機 CLI](local.md)。

## 驗證

```sh
bash scripts/check-lunamica.sh build
bash scripts/check-macos.sh
bash scripts/package-macos.sh artifacts
```

用全新目錄解開 ZIP 並核對附帶的 SHA-256。具備 Metal、Core ML 的 Mac 可另跑 `bash scripts/check-macos.sh artifacts/client-tests "$APP"`，APP 指向解開的 Lunamica.app。測試會用少量合成資料、隨機本機連接埠及獨立暫存目錄。這項測試無法取代真實 35B 的速度與答案驗收。

本機簽章可用於完整性驗證，尚未取得 Developer ID 或 Apple 公證。首次開啟請確認來源，參考 [Apple 的開啟說明](https://support.apple.com/zh-tw/guide/mac-help/mh40616/mac)。不要停用系統保護。更多操作見[快速開始](../../macos/QuickStart.txt)與[本機 CLI](local.md)。
