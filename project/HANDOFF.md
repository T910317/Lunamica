# 接手方式

## Beta.1 候選

先核對 [App 試用範圍](../docs/development/beta1.md)。檢查 ZIP 內 Build.txt、簽章及校驗碼。升級保留舊包，遇到研究選項問題先退純 GPU。模型檔案只讀，測試僅限本機隔離入口。對照組使用完全一致的輸入、權重和補丁。記錄快取命中、最慢請求、錯答、未支援參數和失敗。正式流量仍需另驗。

## HT36 研究分支

<!-- ht36-loader -->
先讀 [第二階段實測](../docs/research/ht36-loader/README.md)，依 [操作說明](../docs/research/ht36-loader/protocol.md) 在獨立建置目錄重跑。用 `python3 -B docs/research/ht36-loader/verify.py` 重算表格。若要驗證新模型，先執行 `lunamica inspect MODEL`，以相同權重、同一 tokenizer 和相同截止規則對照。一般使用維持原建置和原服務。舊模型的轉換、終止符和補丁開關不得自動帶往 Gemma。

## 第一階段

先讀 [跨模型測量方法](../docs/research/ht36/protocol.md)，跑 `python3 -B docs/research/ht36/verify.py` 和 `python3 -B docs/research/ht36/test_route.py`。目前只開發與實測，沒有導流。實機測試之前重新核對排程和權限。

## 前一階段

<!-- ht35 -->
HT35 的測試另行保留。先讀 [實驗結果](../docs/research/ht35/README.md)，執行 `python3 -B docs/research/ht35/verify.py`。實機工作必須重新確認授權、空檔及回退。基準 GPU + ANE 已包含投影及共享專家。38K 分流比較必須把額外成本與 W 相比。

讀取 [目前狀態](CURRENT_STATUS.md)、[前次實驗](EXPERIMENT_LOG.md)、[已知反例](FAILED_APPROACHES.md) 和 [下一步](NEXT_STEPS.md)。核對 git status、所在分支、完整 SHA 及本地工具鏈。先從 [來源核對](../UPSTREAM.md) 和免模型測試開始。

實機實驗請從 [基準指引](../benchmarks/lunamica/README.md) 啟動獨立的本機服務，將原始日誌保留在受控位置。重跑前檢查機器當下工作、權重和設定。舊實驗不構成新環境的操作授權。公開資料只收錄篩選後的合成題結果。原生後端從 git 歷史可取得，無須重用之前的編譯資料夾。
