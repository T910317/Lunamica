# 來源與同步

- 上游 [tinjakr/mometal](https://github.com/tinjakr/mometal)，起點 [afdfa90d736e86aa61b08210e5989818dd958982](https://github.com/tinjakr/mometal/commit/afdfa90d736e86aa61b08210e5989818dd958982)。保留完整基準歷史與 [MIT 原文](LICENSES/MoMetal-MIT.txt)。
- 專案遠端為 [T910317/Lunamica](https://github.com/T910317/Lunamica)。只從 upstream 擷取資料。不要將 Lunamica 的非商業授權變更直接投稿到 MIT 上游。
- [歷史補丁對照表](docs/research/patches.json)記錄原始補丁 SHA-256、完整 commit 與 tree。第 6 組在 [research/metal-indirect](https://github.com/T910317/Lunamica/tree/research/metal-indirect)，未併入主線。其餘依序重建。研究機器的腳本、權重及連線資訊不跟著公開。

完整 clone 後跑 `python3 scripts/check-patches.py`。若只抓單分支，先抓取 `git fetch origin research/metal-indirect`。本機另有原始補丁者可加 `--originals DIRECTORY`，程式會使用臨時 Git 索引重播每個補丁並比對 src 和 shaders。從指定提交重建來源差異可用 `git diff afdfa90d736e86aa61b08210e5989818dd958982 896ad85ccd1d758dbc0acc09b1092a34c39e2b2b -- src shaders`。

同步時從 develop 開 upstream-sync 分支，固定要引入的完整 SHA。先檢查授權、模型檔格式、取樣器、原生切點與測試，再合併及重測。遇到回歸，以新 revert 提交回滾，保留研究證據與上游歷史。
