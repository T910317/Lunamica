# Lunamica · 月雲母

**讓每個人都玩得起 Local AI。**

我們希望你能在自己的 Mac 上轉換手邊的模型，保留原有精度，自己決定要讓快取占用多少記憶體和 SSD 空間。

研發議題　[SSD 快取預算](https://github.com/T910317/Lunamica/issues/2) · [混合精度 MoE](https://github.com/T910317/Lunamica/issues/3) · [本機轉換 GGUF](https://github.com/T910317/Lunamica/issues/4)

**Apple Silicon 上的多請求推理實驗框架**　·　`v0.1.0-alpha`

Lunamica 是 [MoMetal](https://github.com/tinjakr/mometal) 的衍生專案。當多個 Agent 讀取同一份長文件、輪流追問，又有短請求插進來時，我們希望減少重複預填，也讓短請求少等一點。

Rust 負責啟動、設定與四項執行中決策。C++、Objective-C++、Metal 和 Core ML 保留上游的推理能力。這一版以 Qwen4-35B-A3B 4-bit 做實驗，仍有單一模型鎖。請先在獨立服務測試。

[建置](#建置) · [實測紀錄](docs/research/README.md) · [架構](ARCHITECTURE.md) · [重現實驗](benchmarks/lunamica/README.md) · [路線圖](ROADMAP.md) · [授權範圍](NOTICE.md)

在 M4 Max 的五輪合成測試中，八路共用長前綴時，首批完成時間中位數從上游的 23.718 秒降到 4.140 秒。四路獨立輸入沒有加速。原有 C++ 實驗版也能達到相近的共用前綴成績。[查看測試條件與逐輪數據](docs/research/README.md)

## 建置

使用 Apple Silicon Mac、macOS 15 以上、Xcode Command Line Tools、CMake 3.24 以上、Rust stable 和 Python 3.10 以上。完整檢查還需要 rustfmt 與 Clippy。Rust workspace 沒有外部 crate 依賴。建置過程不會下載權重。

```bash
git clone https://github.com/T910317/Lunamica.git
cd Lunamica
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target lunamica --parallel 4
./build/lunamica --version
./build/lunamica --help
```

執行完整的免模型檢查，會另外建置測試程式。

```bash
bash scripts/check-lunamica.sh
python3 scripts/check-patches.py
```

## 試跑

準備本機的相容權重。以下範例只監聽本機，請選未使用的連接埠。保留同目錄的 `lunamica` 與 `mometal` 兩個執行檔。Metal 著色器及其他資源依上游規則載入，請保留原始碼目錄。

```bash
# MODEL 指向本機 mlx-community/Qwen4-35B-A3B-4bit 目錄
./build/lunamica --profile v5b serve "${MODEL:?set MODEL}" \
  --host 127.0.0.1 --port 8089 --no-loop --kv-bits 8 --effort none
```

| 設定 | 適合用途 | 行為 |
|---|---|---|
| `v5b` | 一般實驗，預設 | 共用前綴、長文暫停再續跑、自適應推測解碼 |
| `dual8` | 短題常在相似長度的第二批提早抵達 | 額外評估 2,304 與 6,144 的檢查點，晚到可能變慢 |
| `off` | 關閉研究功能 | 保留相同執行檔，供功能開關對照 |

`off` 和真正的原版分開量測。完整的 GPU＋ANE、DFlash2 與固定權重實驗需要另外指定相容的 Core ML 套件及草稿，參閱[測量方法](benchmarks/lunamica/README.md)。一般啟動範例沒有保證啟用 ANE。

## 目前限制

- 研究版只驗證特定模型與設定。請勿把 4-bit 結果套到 6-bit、其他硬體或其他模型。
- 長文快速重播與正確取值須分開評估。工具必要模式、JSON Schema、繁中混語與多路公平性都有待驗證。
- 請以 [Lunamica 實測](docs/research/README.md) 判斷本專案進度。原有 [MoMetal 文件](docs/architecture.md)、[模型指南](docs/qwen4.md)、[API 參考](docs/configuration.md) 及 [上游跑分](docs/benchmarks.md) 保留原作者的說明，部分行為可能不同。

## 授權

Lunamica 新增部分採用 [PolyForm Noncommercial 1.0.0](LICENSE)。上游 MoMetal 原有部分保留 [MIT](LICENSES/MoMetal-MIT.txt)。請先閱讀 [NOTICE](NOTICE.md)。倉庫公開供檢視及依授權使用，沒有附帶模型權重。
