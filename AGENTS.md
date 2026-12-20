# Lunamica 開發規則

開始前先讀 [目前狀態](project/CURRENT_STATUS.md)、[分工](project/AGENT_TASKS.md)、[交接](project/HANDOFF.md) 與 [授權](NOTICE.md)，核對當前 branch、完整 SHA 和工作目錄。既有使用者變更不得破壞。

- main 保存已驗收版本。從 develop 分出 feat、fix、research、experiment 或 upstream-sync。多人同時寫檔時每人使用獨立 worktree 和明確負責範圍。避免平行修改共用介面，串接後交由另一個角色驗收。
- 新增排程規則先寫邊界反例，保留 C++ 對照。避免持有跨請求指標，Rust ABI 限定固定寬度純量。保持原有模型鎖、取消和還原順序，改動前須有測試。
- 先跑 `bash scripts/check-lunamica.sh`。調整推理路徑再做實機測試，保存完整 SHA、權重、草稿、KV、旗標、冷暖狀態、時間、失敗與修復。重現指引在 [benchmarks/lunamica](benchmarks/lunamica/README.md)。
- 研究判斷與核心程式由架構負責人審查。資料處理、查核及測試以本地工具和獨立上下文優先。記錄實際執行角色。不得把測試替身當作模型實測。
- 同一台推理主機一次只跑一組實驗。未經使用者授權不得中斷服務、下載權重、改動正式路由或發布資料。若已授權隔離，先確認閒置、安排中止復原，結束驗證模型、API、工具及測試埠。
- 不提交權重、憑證、私人提示、用戶日誌、機器識別資訊或編譯產物。合併前檢查整段新增歷史。保留上游署名及 MIT 文字。更新 [研究紀錄](project/EXPERIMENT_LOG.md) 與後續工作。

## 同步與發版

依[同步流程](project/SYNC.md)操作。推送前逐筆做程式掃描、本機模型複核及對應的本機測試。任一項有疑慮就停止。只自動推送到本專案的 `feature/*`、`research/*` 和 `develop`。測試分支在 GitHub CI 實際跑綠後，才可將完成的成果快轉進 develop，並核對 develop 自己的 CI。先備份並試還原，只清理確定已合併且沒有在用的分支。進 main、發版（含預發版）、改授權條款、處理敏感疑慮或刪未合併成果均須另行取得維護者明確同意。研究失敗也記入 [實驗日誌](project/EXPERIMENT_LOG.md)。
