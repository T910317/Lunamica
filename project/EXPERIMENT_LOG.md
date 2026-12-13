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

## HT01 原生混合精度實驗

- 從 develop 的 2e48b427e02a3371cd56bf77ba78ca520dd773c4 分支開始。保留原版 Q4 路徑。第一個原生目標是已融合 HC 的 MLX affine g64，路由專家與 PLE 表使用 Q6，共享專家、詞嵌入、注意力與輸出頭使用 Q8，HC、路由與 GDN 小投影使用 BF16。
- 實驗以 GPU 為限，停用 Tile288、ANE、迴圈和推測解碼。透過 `--ane-models off --no-ane-share --no-loop --no-dflash --mtp off --no-pld --kv-bits 8` 重現。保留原始權重，無需轉檔。
- `bash scripts/check-ht01.sh` 測試合成權重、佈局錯誤、Metal 單元與投影邊界。原生建置另用 `bash scripts/check-lunamica.sh`。全模型、長文、混語與工具呼叫須另做實機驗收。

### 可選輸出層 LoRA

限定 HT01 的 GPU 單列取樣。把 `LUNAMICA_OUTPUT_PEFT` 指向 plain PEFT 的 BF16 lm_head 目錄才會開啟。兩組都需停用推測解碼與磁碟前綴快取，並重開行程。模型權重保持唯讀。先產生完整分數，再套用增量與重算 argmax，避免貪婪解碼沿用舊答案。

設定 `HT01_TEST_PEFT` 後執行 `bash scripts/check-ht01.sh` 會加入獨立輸出層測試。Mini 的 rank 37 實際矩陣搭配合成輸入，248,320 個分數與 CPU 參考值的最大絕對誤差 1.53e-7，最高分 token 一致。這項測試沒有使用真實模型的隱藏狀態。補丁對語言品質的影響須另測。

`cmake --build build --target qwen4_e2e` 後執行 `python3 tests/ht01/mini_model.py build/qwen4_e2e --long`。以兩層合成模型及 rank 1 測試補丁驗證 3、9、128、2051 列。每個階段重開程序，檢查預填、指定輸入的逐步解碼及貪婪解碼。啟用前、啟用後與移除後的最高分 token 為 13 → 31 → 13，移除後所有留存分數的雜湊與基準相同。這只驗證計算與復原，沒有在執行中更換權重。
