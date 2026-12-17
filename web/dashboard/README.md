# Lunamica Web 後台 · 第一版交接指南

這是一套可替換的參考前端。歡迎自行設計介面，使用 JavaScript SDK 或自行實作 HTTP 客戶端。無須編譯 Metal、下載模型或接觸推理主機。這份文件描述本機原型的 v1 契約。正式 Lunamica 引擎尚未提供這組管理 API。

![ANE 使用率與多槽管理預覽](preview.png)

## ANE 優先

第一排顯示整機 Apple Neural Engine 的模擬忙碌時間佔比、最近 60 秒的有效樣本平均與峰值。卸載 Hermes 槽可試看 0%，讀取失敗時顯示「—」。無須切換到特定槽位。Diagnostics 匯出包含同次取樣。數字不代表晶片算力達成率或 Lunamica 程序占比，詳見 [ANE 欄位](API.md#ane)。

## 選一條路開始

| 目的 | 入口 |
| --- | --- |
| 直接試玩 | 雙擊 [Lunamica.html](Lunamica.html)。整個模擬服務在瀏覽器記憶體內，重新整理會還原。 |
| 比對原始設計 | [original-v1.html](original-v1.html) 保留第一版原檔，[桌面預覽](preview.png) 和 [手機預覽](mobile.png) 為首版截圖。 |
| 重做 UI | 用 Node.js 22 以上執行下方指令。先看 [獨立前端](src/example.html) 與 [SDK 型別](src/sdk.d.ts)。 |
| 不使用 JavaScript | 依 [HTTP v1 文件](API.md) 呼叫同一個模擬服務。 |

在本目錄執行（從倉庫根目錄先進入 web/dashboard）。啟動不需 npm install，按 Ctrl+C 停止。

    node server.cjs

- [原版後台](http://127.0.0.1:18471/) 和 [極簡替代前端](http://127.0.0.1:18471/example) 共用同一份模擬狀態。可開兩個分頁，在後台卸載模型，回到範例按「重新讀取」。
- 若埠被占用，可用 `PORT=18472 node server.cjs`，依終端顯示的網址開啟。重開服務或按重設才還原。切換示例主機也會重設所有槽位。
- 預設只監聽本機。沒有帳號、遠端配對與持久化，請勿將此示例暴露在區網或網際網路。沒有連接正式推理服務、載入模型或讀取私人日誌。

## 誰負責什麼

| 層 | 檔案 | 責任 |
| --- | --- | --- |
| 參考前端 | [index.html](src/index.html)、[app.js](src/app.js) | 畫面、操作確認、選取和暫停、搜尋、趨勢折線、熱圖餘暉、下載 |
| 客戶端 | [sdk.js](src/sdk.js)、[sdk.d.ts](src/sdk.d.ts) | 以 Promise 統一讀取、取樣、估算、命令。可注入自訂傳輸。 |
| HTTP 介面 | [server.cjs](server.cjs) | 路由、來源與大小限制，靜態資源白名單。HTTP 版不向瀏覽器傳送模擬器。 |
| 模擬服務 | [simulator.js](src/simulator.js) | 持有槽位、佇列、預算、活動樣本、診斷與事件。無 DOM 依賴。 |

前端只讀資料快照。變更一律送命令，收到新快照才更新畫面。替代前端可以整套移除原版 HTML、CSS、app.js，直接讀 API。開發時把 /api/v1 反向代理到模擬服務，保留本機同源限制。透過瀏覽器直接載入 SDK 時使用普通 script，Node 使用 CommonJS。型別檔供 TypeScript 專案匯入。

### 最小接入範例

在同源 HTML 中載入 SDK 即可。

```html
<pre id="slots"></pre>
<script src="/sdk.js"></script>
<script>
const api = createLunamica(httpTransport())
api.state().then(state => {
  document.querySelector('#slots').textContent =
    state.slots.map(s => s.name + ' · 等候 ' + s.queued).join('\n')
}).catch(error => { document.querySelector('#slots').textContent = error.message })
</script>
```

### 交付與驗收

- 編輯 src 之後執行 `node build.cjs` 重新產生可雙擊的單檔。勿直接修改產出檔。原始第一版不會被覆蓋。
- 執行 `node contract.cjs`，同一組測試分別走記憶體和隨機回環埠。包含 MoE 和 Dense、槽位生命週期、超額拒絕、診斷去名、實例隔離及跨來源限制。
- 選用 `node browser.cjs` 需另備 Playwright 和 WebKit，可用 PW_EXE 指定 WebKit 執行檔。測試會開臨時服務，結束即停止。
- 新設計至少驗證桌機與手機、讀取失敗、取消卸載、記憶體不足、停止併發、凍結熱圖、日誌過濾與診斷匯出。監看時避免多筆取樣請求堆積。
- 要接正式引擎，另建管理服務轉接層，將現有健康、模型清單與預熱介面映射到服務端。槽位控制、真實專家遙測、記憶體估算和逐項診斷仍須實作。真機版需有明確資料來源標示、配對驗證、讀寫權限、操作衝突處理和隱私測試。缺值顯示「未提供」，禁止以模擬值補齊。此版 UI 只接受 simulation=true。
- 同一主版本只增加選填欄位，移除或變更欄位語意時另開 v2。正式上線前以相同契約進行跨前端驗收，不將實驗開關設成正式預設。

本包供本機交接，尚未發布套件或變更原專案授權。公開散布前需依 Lunamica 專案的 LICENSE 與 NOTICE 確認範圍。
