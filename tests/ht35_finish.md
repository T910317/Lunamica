# HT35 三段預填的最後一層

`LUNAMICA_HT35_FINAL=1` 只作用於原生混合權重、已載入輸出補丁、每塊上限 2,048 列的純文字 `run_triple`。三段合計必須大於 4,096 列，普通短請求、4,096 列以內的縮短邊界及短續算保持原路徑。預設關閉。只接受完整字串 `1`。取消開關即可回退。

## 讀取與等待關係

1. `qwen4_load.mm` 分別配置三段的 h、x、y 和注入緩衝區。正常執行順序每層只經過一次。若步驟數、索引、循環、保存或跨層混合旗標不符合，策略一律停用。另排除 dump、逐層剖析、編輯、MTP、DFlash、PLD、待提交的推測狀態、多模態及 HT35 bridge。即使前一輪遇錯已撤下 bridge，只要 `LUNAMICA_HT35` 仍存在就不啟用。
2. `qwen4_forward.mm` 每層的輸入混合、PLE、整個 phase A 都保留。注意力、KV 與 GDN 的狀態更新先完成編碼，維持三段的因果順序。phase B 仍等待該段 `PACK_OUT`，讀取分支投影，再執行 `hc.encode_inject_mix`。每個會供下一層使用的 MoE 都完整計算。
3. 最後一步已沒有下一層。正常文字結尾只從第三段 h2 的最後一列讀取隱狀態，故第三段仍完整執行 MoE、共享投影、最終注入與輸出頭。若還有後續輸入，原程式也不讀這次三段的最終隱狀態。每次進入下一塊之前 `tfc_hc_tile` 會以新 embedding 覆寫每個有效的 h 元素。分段內每一筆仍保留完整注意力與遞迴狀態。
4. 取消只在三段工作結束後生效，會提交處理過的 token 與 KV 範圍並回傳空輸出。`qwen4_state.mm` 保存 KV 頁、GDN、PLE 等狀態，不會讀取這三段的 h/x/y 暫存區。使用最終層隱狀態的 dump、MTP、DFlash 等消費者已由前置條件排除。
5. 省略處先結束現有 encoder，依原有 commit 路徑送出，再返回。沒有配置新的鎖、事件、回呼或等待。既有 `PACK_OUT` 已有等待者，未提交的 `PACK_SH` 不會消耗事件序號或產生等待。保留原有失敗排空和重置機制。只有三段工作全部成功後才記錄本次省略量。

## 檢查

從專案根目錄執行離線檢查。C++ 測試按既有排程模擬各段讀寫順序、終端輸出和後續狀態。Python 測試檢查預期回呼數與故意錯誤的紀錄。兩者均不使用 GPU。

```sh
bash scripts/check-lunamica.sh build
clang++ -std=c++20 -Wall -Wextra -Werror -Isrc/models/qwen4 tests/ht35_finish.cpp -o build/ht35_finish
build/ht35_finish
python3 -B tests/ht35_finish.py
```

下列兩項只在已獲授權且空閒的 Apple Silicon 上執行。會建立暫時的合成兩層模型、PEFT 與 Core ML 投影包，不讀正式權重。分別對照共享專家在 Core ML 和 GPU 的情形。對比 CLI 的前八名分數與 PEFT 關係式，檢查末層非零共享與路由專家、非終端批次、故意拋錯、回呼和省略數量。CLI 分數只有六位小數。測試不能取代完整權重、逐位 logits 或故障後同程序續跑的驗證。

```sh
python3 -B tests/ht35_finish.py --metal build/mometal
python3 -B tests/ht35_finish.py --metal build/mometal --gpu-shared
```

`[ht35-final]` 每行只記一個成功且有省略的 triple。下表為 256 列投影、已啟用共享投影時的預期值。每段的 `shared_subblocks` 依實際分塊向上取整。只有原本要送至 Core ML 的共享投影才計入。正常完成回呼數應比原版減少相同數量。

| 輸入長度 | 省略段數 | 省略 MoE 列數 | 省略路由槽數 | 省略共享子塊 |
|---:|---:|---:|---:|---:|
| 4096 | 0 | 0 | 0 | 0 |
| 4097 | 2 | 3072 | 24576 | 12 |
| 6144 | 2 | 4096 | 32768 | 16 |
| 6145 | 3 | 6144 | 49152 | 24 |
| 12288 | 3 + 2 | 6144 + 4096 | 49152 + 32768 | 24 + 16 |
