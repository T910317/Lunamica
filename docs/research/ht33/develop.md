# Lunamica 開發分支與 HT33 的界線

> 下文保留四張開發 PR 合併時的歷史快照。後續本機整合與仍在研究的支線見[開發線整合紀錄](../../../project/EXPERIMENT_LOG.md#開發線整合紀錄)。整合時 #8 已關閉，#9、#12 仍是草稿。

2026-12-17，已在 GitHub 讀回四張開發 PR 的目標、來源、合併狀態與提交。以下按合併順序排列。

| PR | 修正和實測 | 合併提交 |
| --- | --- | --- |
| [#6 SSD 容量與成本](https://github.com/T910317/Lunamica/pull/6) | 即使保留空間設成零，仍須容納整份檔案。核對容量溢位、十進位估算、進位及 Rust 與 C ABI 邊界。 | [3f4729d](https://github.com/T910317/Lunamica/commit/3f4729da75bd27a040ed309bf26b3717ffccf1b1) |
| [#7 GGUF 預檢](https://github.com/T910317/Lunamica/pull/7) | 驗證檔頭、張量資料區、檔案截斷、分片歸屬及估算。六份現有 GGUF 每份各有 882 個張量，都是尚未驗證架構對應的 `qwen4exp`，程式依預期停止。 | [bab42fa](https://github.com/T910317/Lunamica/commit/bab42fac1462b1dc8c842acffb9ed954e91e948c) |
| [#1 排程重播](https://github.com/T910317/Lunamica/pull/1) | 對齊原生版本的移交、取消時機與計時。加入反例、嚴格輸入檢查，以及報表和排程決策的比對。 | [d4135ea](https://github.com/T910317/Lunamica/commit/d4135ea6c9dc859e5d8ce7a0d975cf5bb4dbcb4c) |
| [#5 混合精度盤點](https://github.com/T910317/Lunamica/pull/5) | 檢查索引分片、取值範圍和張量角色。十個 MLX 分片中 225 組符合公開版 Q4 規格、662 組不符、167 組屬其他模組。另由 HT33 真正載入同一顆混合精度模型。 | [5c185d8](https://github.com/T910317/Lunamica/commit/5c185d8bd65259293068c62ba9be579d66fb5362) |

- [develop](https://github.com/T910317/Lunamica/tree/5c185d8bd65259293068c62ba9be579d66fb5362) 依序包含四筆合併，`main` 仍在 `6ef43824ccbc866181ec7bafcf6afbe0308b40f0`。整合狀態的 macOS 驗證為 Rust 37 項、Python 56 項、CTest 7/7、C ABI 149,115 組、排程回呼 1,080 組。本機的 `develop` 也已從 `2e48b42` 快轉到同一提交，與 `origin/develop` 比對雙向均無差異。另以乾淨複本從頭建置並通過相同檢查。這些是本機驗證。
- [#8](https://github.com/T910317/Lunamica/pull/8) 和 [#9](https://github.com/T910317/Lunamica/pull/9) 保持開啟且為草稿，來源仍分別是 `768c77797317b65a35859bcd4174606e12ddd373` 和 `7c813bb19361325edfce1ebe74f9783e31f8224d`。未修改兩張保留中的 PR。
- 公開版交付排程模擬器、容量決策、GGUF 預檢、混合精度相容性報告。尚未自動寫入 SSD、執行 GGUF 轉檔或發布 Heretic 原生引擎。實驗速度取自獨立研究分支。
- 本機 `experiment/ht33-kv` 在 `3935167414b82eb792bc6d48e7c07a9d8c7f8618` 整合上述公開版和 [HT32](../ht32/README.md) 的 `ad93fb831ad415cfac621697805e949fe3c2bec9`，後續實驗保持獨立。未在正式服務或公共倉庫套用這批實驗。
