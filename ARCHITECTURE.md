# Lunamica 架構

## v0.2 桌面與本機服務

SwiftUI → `lunamica local` → `mometal serve`。App 子程序直接替換為最終引擎，維持相同 PID。服務只接受回環連線。App 在送出訊息前核對引擎擁有已接通的 socket，並經由 `/v1/models` 讀回模型名稱和輸出入總上限。聊天走 OpenAI 相容的 SSE 介面。App 結束時先停止自己的子程序。引擎也會透過 kqueue 監看已驗證的直接父程序，以處理 App 異常結束。

GPU 為預設。選擇 NPU 時，Core ML 只分擔符合條件的長文工作。選擇文件快照時，模型後端共用現有 KV 頁面，快照受窗口、一般槽位、記憶體壓力與完整前綴限制。無法驗證時重讀。純 GPU 基準關閉這些選項並保留模型設定。詳細行為見[本機啟動](docs/development/local.md)。

## v0.1 呼叫路徑

1. `crates/cli` 選擇設定，透過 Unix exec 啟動同目錄的 `mometal`。沿用原程序的 PID、標準輸出、結束狀態與訊號處理。沒有第二層 HTTP 代理。
2. `src/server/server.cpp` 完成請求解析、預先分詞和工具判斷，透過 [C ABI](src/server/lunamica_policy.h) 呼叫 [Rust 策略](crates/policy/src/lib.rs)。每次只傳整數，無指標或張量跨語言傳遞。
3. C++ 保管模型鎖、等候票、前綴快照、還原位置、計時及取樣器。Qwen4 的 Objective-C++ 後端檢查實際計算區段和暫停位置。Metal、Core ML 與權重載入沿用原引擎。
4. 記錄實際首段、讓出位置、還原與快取命中。策略願意讓出不保證已經成功存回分支。最終以客戶端首字時間、完成時間和答案驗收。

| Rust 函式 | 輸入與效果 |
|---|---|
| `luna_short_v1` | 已分詞的純文字請求，沒有圖和工具，啟用讓出，輸入最多 512，輸出上限 1–64 |
| `luna_first_v1` | 有等待者或十秒內有相近長度的批次時選擇原生首段，差距最多 512。預設提早位置為 2,304，僅 dual8 啟用 |
| `luna_second_v1` | 首段未讓出、實際分支夠遠且尾段可分塊時，回傳到第二個檢查點的長度。計算以同一起點的相對位置為準 |
| `luna_bypass_v1` | 每請求累計到第 8、16、24、32 輪，視接受率、時間、產出和剩餘上限判斷是否退回逐字解碼。只在已允許的推測路徑生效 |

## 界線與可替換性

現階段只有 CLI 與上述決策由 Rust 接手。伺服器、完整排程生命週期、模型鎖、快取配置、Metal 核心與 ANE 路徑仍在原生端。Rust 是靜態連結，ABI 不持有借用資源。停止使用草稿後保留原取樣器狀態。後續更動先用新函式版本與對照測試，再移除舊介面。

需要純 C++ 控制組時，使用獨立目錄編譯。此版本含 v8 補丁及 C++ 決策，與未修改上游、歷史 v5b 分開標註。

```bash
cmake -S . -B build-cpp -DLUNAMICA_RUST=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpp --target mometal --parallel 4
```

## 排程模擬器（`crates/sim`）

`lunamica-sim` 提供免模型的固定速率重播，支援先到先服務與 `--seed`／`--seeds` 任意取鎖順序。`v5b`、`dual8`、`off` 保留單次讓位模型，只呼叫 `luna_first_v1`、`luna_second_v1`、`luna_short_v1`，不含 SHORT3 之後的多次讓位、額度、互動客人與停靠。`local` profile 對應 `lunamica local` 非基準模式的排程控制流，呼叫 19 個 Rust 決策函式並輸出停靠客人最長等待與長文累計暫停，但仍省略 `TOOL_PREFIX`／`TOOL_SPAN`／`COLD_GUEST` 隱式系統切點、實際鎖競爭與 500 ms 重試、8 ms 同伴等待、2 秒邀請逾時、快照成本與驅逐、推測解碼批次與提早停止 token；`OLDEST_GUEST`／`ADVANCE_TURNS` 與 `lunamica local` 一樣維持關閉。詳細限制見[基準指引](benchmarks/lunamica/README.md)。

## 後續設計

先拆開請求佇列與執行器，再拆快取索引及配置。以可取消的狀態機管理公平性、記憶體預算和快取淘汰。CPU、GPU、ANE 的分工須用分層計時與正確性驗證支持。獨立後端、新量化與 Swift 管理介面仍在規劃階段。
