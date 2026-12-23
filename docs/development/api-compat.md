# 和 OpenAI 相容端點的差異

接第三方用戶端（桌面聊天程式、代理框架）之前先看這一頁。這裡只列和一般預期不同的地方，以 `feature/beta1` 的 `/v1/chat/completions` 為準。多數行為承襲上游。

「端點」「收下但不生效的欄位」「工具呼叫」三節，是用替身模型對真正的連線處理程式實際發請求確認的，標明「讀程式」的那一句除外。其餘各節是讀程式確認的。全部沒有用真實模型驗證。

## 端點

| 端點 | 狀況 |
|---|---|
| `GET /health`、`GET /v1/models` | 有 |
| `POST /v1/chat/completions`、`POST /v1/completions` | 有 |
| `POST /v1/messages`、`POST /v1/messages/count_tokens` | 有，Anthropic 格式 |
| `POST /v1/prewarm`、`POST /v1/messages/prewarm` | 有，本專案自有 |
| `/v1/embeddings`、`/v1/responses` | 沒有，回 404 |

需要向量的用戶端要另外找來源。

## 收下但不生效的欄位

下列欄位不會回錯誤，也沒有任何作用。用戶端不會知道。

| 欄位 | 實際結果 |
|---|---|
| `response_format`（`json_object`、`json_schema`） | 照常輸出自由文字，不保證是 JSON |
| `frequency_penalty` | 忽略。要抑制重複請用 `presence_penalty` 或 `repetition_penalty` |
| `logit_bias` | 忽略 |
| `logprobs`、`top_logprobs` | 忽略，回應裡沒有 `logprobs` |
| `n` 大於 1 | 只回一個 `choices` |

最容易出事的是 `response_format`。用戶端以為拿到 JSON，解析失敗時看起來像模型品質問題。需要結構化輸出時，請在提示裡寫明格式，並由用戶端自行驗證。

## 預設值

請求沒帶這些欄位時使用的值。

| 欄位 | 這裡 | OpenAI |
|---|---|---|
| `presence_penalty` | 0.4 | 0 |
| `temperature` | 1.0 | 1 |
| `top_p` | 0.95 | 1 |
| `top_k` | 20 | 沒有這個欄位 |
| `repetition_penalty` | 1.0（不作用） | 沒有這個欄位 |
| `max_tokens` | 131072，再依剩餘的上下文裁切 | 依模型上限 |

`presence_penalty` 的 0.4 會讓同一組提示在這裡和在其他引擎上有不同的文風。要和其他引擎比較輸出時，請明確帶 `"presence_penalty": 0`。

`max_completion_tokens` 可以代替 `max_tokens`。兩個都帶時用 `max_tokens`。

## 工具呼叫（Qwen4）

以下適用於 `LUNAMICA_QWEN4_TOOLS=1`，`lunamica local` 會自動設定。

- 帶 `tools` 時，伺服器會在最前面多插一則 system 訊息，說明工具呼叫的格式。用戶端自己估的輸入長度會比 `usage.prompt_tokens` 少。
- `tool_choice` 為 `required` 或指定函式時，串流會整輪緩衝，結束後才一次送出。`parallel_tool_calls` 為 `false` 時，從第一個工具呼叫出現起也會緩衝（這一句是讀程式）。用戶端的首字逾時要放寬。
- 強制使用工具而模型沒有產生合法的呼叫時，不會回一段普通文字。非串流回 HTTP 502。串流回 200，內容只有一筆 `error` 事件和 `[DONE]`。
- 工具定義的 `parameters` 可以是物件、省略或 `null`。省略和 `null` 意思相同，代表這個函式沒有參數。其他型別回 400。

## 有支援、值得用的

- `stream_options.include_usage`：串流結束前多送一筆 `usage`。
- `usage.prompt_tokens_details.cached_tokens`：這次請求有多少輸入直接取自快取。
- `/v1/models` 的 `context_length` 與 `max_model_len`：目前載入模型的上下文長度。
- `seed`、`stop`、`top_k`、`repetition_penalty`。

## Gemma 4

Gemma 4 純文字路徑的做法相反。不認得的欄位一律回 400，包含上面「收下但不生效」的那幾個。`max_tokens` 和 `max_completion_tokens` 同時出現也會回 400。
