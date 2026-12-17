# Lunamica 管理 API v1 · 本機模擬契約

執行 `node server.cjs` 後，根網址為 `http://127.0.0.1:18471/api/v1`。僅供原型，同一程序的用戶端共享狀態。這組路徑獨立於模型推理的 /v1 路徑。HTTP 用 UTF-8 JSON，POST 必須使用 application/json，本文最多 8192 bytes。SDK 的 HTTP 逾時為 5 秒。單機無驗證，不支援跨來源呼叫。

| HTTP | SDK | 成功結果 |
| --- | --- | --- |
| GET /state | api.state() | 完整 State，含 Log 和 Diagnostics |
| GET /activity?id=1 | api.activity(1) | 該槽的單次 Frame |
| POST /estimate | api.estimate(config) | cost 與 available，皆以 GB 表示，不改設定 |
| POST /command | api.command(action, args) | 完整 State，可附 selected 和 problem |

範例中的位址需在開啟服務的同一台 Mac 使用。

```sh
base=http://127.0.0.1:18471/api/v1
curl "$base/state"
curl "$base/activity?id=1"
curl -H 'Content-Type: application/json' "$base/estimate" \
  -d '{"name":"Design","m":1,"ctx":"32K","limit":1,"mode":"GPU"}'
curl -H 'Content-Type: application/json' "$base/command" \
  -d '{"action":"send","id":1}'
```

## 狀態與畫面

完整型別見 [sdk.d.ts](src/sdk.d.ts)。識別槽位使用 id，不依賴陣列位置。重設後 id 可重用。

- version 固定 1，simulation 固定 true，capacity 是 16 或 128 GB，auto 代表持續補入示例請求。
- models 每筆為 [名稱, 量化, 權重示例 GB, 層數, 專家數]。m 從 0 起算，僅對目前清單有效。專家數 0 代表 Dense。
- slots 每筆為設定加上 id、live、active、queued、estimateGB。live 表示已載入，active 和 queued 為執行與排隊數。estimateGB 代表載入後的估算，即便已卸載也會保留。
- metrics.prefill 和 decode 是全機示例 tok/s，usedGB 為已用 GB，hitPercent 範圍 0–100。預算模型只用於操作示範，包含系統預留 4 GB，不能預測個別 Mac 能載入哪些模型。
- events 由新到舊最多 300 筆，time 為主機當地時分秒，level 為 INFO、WARN 或 ERROR，src 為 HOST 或槽位標記，msg 為文字。前端用純文字呈現，不把事件插入可執行 HTML。Log 匯出按當前篩選結果。
- diagnostics 包含 simulation、at（ISO UTC）、node、usedGB、去除自訂名稱的 slots 和 checks。檢查項格式為 [項目, 是否需注意, 說明]。匯出只使用 diagnostics，不要直接匯出整份 State。
- Frame 包含 id、at（Unix 毫秒）、kind、phase、layers。layers 每列是一層，索引從零開始。moe 每列列出本輪選中的專家編號，示例為八位。dense 列出階段編號 0–4，依序為輸入、注意力、投影、前饋、輸出，phase 表示目前層。空列代表無活動。每次讀取生成新樣本，兩位觀察者不保證取得相同亂數。熱圖的衰減由前端計算，不能當成累計調用次數。
- 參考 UI 每秒讀取 State，活動間隔可選 400、1000、2000 毫秒。暫停熱圖不停止推理，暫停 Log 只凍結日誌視圖。背景分頁暫停輪詢。

## 指令與副作用

HTTP 將 action 與參數放在同一 JSON 物件。例如 SDK 的 `api.command('load',{id:3})` 對應 `{"action":"load","id":3}`。

| action | 參數 | 效果 |
| --- | --- | --- |
| save | Config | 省略 id 建立，指定 id 覆寫。儲存會卸載該槽並清空工作，最多 32 槽。 |
| remove | id | 刪除該槽及工作，保留至少一槽。 |
| load | id | 預算允許才載入，重複載入不清空工作。 |
| unload | id | 取消此槽工作並釋放示例記憶體。 |
| send | id | 已載入的槽增加一筆模擬工作，工作上限 128 筆。 |
| traffic | enabled 布林 | 開啟持續補入或停止新增，停止後原工作繼續。 |
| reset | capacity 為 16 或 128 | 重置所有槽位與記錄，僅供模擬。 |

Config 包含 name（去空白後非空，原長度最多 24 個 UTF-16 單位）、m（模型索引）、ctx（8K、32K、64K、128K、192K）、limit（1–8 的整數）、mode（GPU 或 GPU + ANE），以及選填的正整數 id。估算編輯中的槽位時帶上該 id，可用額度會加回原槽占用。

## 錯誤與接手規則

- 成功採 200。selected 是建議選取的槽位 id。記憶體超額回 200 並附 problem 等於 MEMORY_BUDGET，保留未載入狀態、增加 ERROR 事件，前端應打開診斷。只看 HTTP 狀態碼不夠。
- 錯誤回 JSON 物件，error 為訊息。400 表示參數、狀態或槽位錯誤，403 來源不符，404 未知路徑或方法，413 本文過大，415 格式不符。SDK 以 rejected Promise 回報。連線中斷時保留最後畫面並標出錯誤，先重讀狀態，不要盲目重送新增或刪除。
- 本版沒有多使用者衝突保護。覆寫、刪除或卸載由用戶端先向操作人確認。自訂傳輸是 async (method, data) => result，method 限 state、estimate、activity 或 command。傳入 createLunamica 即可替換 HTTP 傳輸。切換後完整測試包含預算拒絕與錯誤路徑。

## ANE

每份 State 的 metrics.ane 與 diagnostics.ane 指向內容相同的選填樣本，沿用 v1。下例為虛構資料。

```json
{"scope":"host","source":"simulated","endMs":1797548400000,"windowMs":1000,"busyMs":715,"percent":71.5}
```

- endMs 是 Unix 毫秒視窗終點。windowMs 為 1000。percent = 100 × busyMs / windowMs。多路重疊只算一次，量測目標為整機 ANE 忙碌時間比例，不表示可用算力、能耗或單一程序占比。
- source 為 simulated 時，模擬器根據設定 ANE 的執行中工作量生成示例。數值為零表示此窗模擬閒置。沒有硬體來源時用 unavailable，busyMs、percent 為 null。舊版未提供欄位、讀取失敗、視窗過期或數字無效時，首頁顯示「—」並清除歷史。
- 首頁以本機時鐘判斷，時間差達 4 秒的樣本不採用。只統計近 60 秒內已收到的有效秒窗，同一秒更新取最後一筆，不以 0 補空白。
- 真機接入需要另行驗證硬體忙碌計時來源、範圍與單位，擴充來源型別並做閒置及負載對照。Core ML 派工、完成回呼、ANE UP 與 L0/L1 頻寬事件只能另列活動證據，不可換算為此百分比。
