# Lunamica

<!-- ht36-loader -->
**HT36 研究分支**　[本機模型檢查與 Gemma 4 E2B 純文字實驗](docs/research/ht36-loader/README.md) · [建置及 MLX-LM 對照](docs/research/ht36-loader/protocol.md)。此功能未收錄在下方的 alpha.2 App。

<!-- ht35 -->
**效能研究**　[HT35　M4 Max 混合 MoE 的效果及限制](docs/research/ht35/README.md) · [重現方法](docs/research/ht35/protocol.md)

在 GPU + NPU 模式下可勾選「HT35 Metal 分塊加速（實驗）」。預設關閉。額外的 Core ML 專家分流尚未測到穩定增益，只供命令列實驗。

**讓每個人都玩得起 Local AI。**

我們希望你能在自己的 Mac 上轉換手邊的模型，保留原有精度，自己決定要讓快取占用多少記憶體和 SSD 空間。

研發議題　[SSD 快取預算](https://github.com/T910317/Lunamica/issues/2) · [混合精度 MoE](https://github.com/T910317/Lunamica/issues/3) · [本機轉換 GGUF](https://github.com/T910317/Lunamica/issues/4)

**Apple Silicon 上的多請求推理實驗框架**　·　`v0.2.0-beta.1` 候選分支

這個分支新增模型相容性檢查、記憶體估算、串流復原和可選的「解題」模式。長時間使用建議選 GPU。[候選版本範圍](docs/development/beta1.md)列出檢查方式與限制。下列下載連結仍指向公開的 Alpha.2。

[下載 Alpha.2 Mac App](https://github.com/T910317/Lunamica/releases/download/v0.2.0-alpha.2/Lunamica-v0.2.0-alpha.2-macos-arm64.zip) · [發版頁與 SHA-256](https://github.com/T910317/Lunamica/releases/tag/v0.2.0-alpha.2) · [候選版說明](macos/QuickStart.txt) · [效能和限制](docs/research/alpha1/README.md)

## 在 Mac 上開始

1. 準備 Apple Silicon Mac、macOS 15 以上和相容的本機 Qwen4-35B-A3B MLX 模型。壓縮檔已包含 App、兩個命令列程式和 Metal 原始碼。權重及補丁須自行準備。
2. 核對下載來源和 SHA-256，解壓縮，打開 `Lunamica.app`。這是本機簽章的預覽版，沒有 Developer ID 或 Apple 公證。首次開啟如遇提示，請先核對來源，參考 [Apple 支援](https://support.apple.com/zh-tw/guide/mac-help/mh40616/mac)。
3. 選取含 `config.json`、`tokenizer.json` 和 `.safetensors` 的資料夾。原版 4-bit 使用 GPU，補丁留空。實測的混合 6/8-bit 模型可搭配 v3.2 輸出層 PEFT。先以 GPU 和 32K 啟動，看到「運作中」即可聊天。

| 想做的事 | 操作 |
|---|---|
| 降低第一次閱讀長文的等待 | 實驗選項「GPU + NPU」需要混合 6/8-bit g64 與相容補丁。第一次需在本機建立約 2.64 GiB 的投影檔 |
| 對同一份表格連問多題 | 啟動前勾選文件快照，再用「單次查表」保留文件、改問題。短答上限 24 token，最多四份符合條件的快照 |
| 連接本機程式 | 預設 API 為 `http://127.0.0.1:8089/v1`，模型名稱 `lunamica-qwen4`。只在可信任的本機使用，無需登入 |
| 關閉實驗加速 | 點「用純 GPU 基準重啟」，保留選定模型、補丁、KV16、上下文與連接埠 |

模型載入後才接受請求。預設不自動啟動推理，退出 App 會停止它啟動的服務。32K～192K 是可設定的輸入與輸出合計上限。能否使用取決於模型及可用記憶體，35B 實測主機有 128 GiB 統一記憶體。測過的 `mlx-community/Qwen4-35B-A3B-4bit` 共 7 個權重分片，約 29.95 GiB。混合 6/8-bit 共 10 個分片，約 43.82 GiB。這是本次檔案大小，無法推算最低記憶體需求。

## 研究範圍

Lunamica 是 [MoMetal](https://github.com/tinjakr/mometal) 的衍生專案。當多個 Agent 讀取同一份長文件、輪流追問，又有短請求插進來時，我們希望減少重複預填，也讓短請求少等一點。

SwiftUI 提供桌面操作和串流對話。Rust 負責啟動、設定和排程策略。C++、Objective-C++、Metal 和 Core ML 負責推理。多個請求仍共用一把模型鎖，請先在獨立服務驗收。

[建置](#建置) · [實測紀錄](docs/research/README.md) · [架構](ARCHITECTURE.md) · [重現實驗](benchmarks/lunamica/README.md) · [路線圖](ROADMAP.md) · [授權範圍](NOTICE.md)

以下是 alpha.1 的歷史數據。在 M4 Max 128 GiB 上，混合 6/8-bit 模型搭配 v3.2 補丁，啟用 GPU + NPU 後，五組 3.8 萬 token 冷讀的首字等待中位數由 21.12 秒縮短至 14.20 秒。這裡從引擎就緒後送出問題開始計時，啟動、建立投影和載入權重的時間另計。四份不同文件各問 16 題，GPU 共花 589.93 秒，開文件快照後為 54.24 秒，另加 NPU 為 42.66 秒。三組都是 64 題全對。這組固定查表的加速不適用於一般對話。[查看條件、實測與回歸問題](docs/research/alpha1/README.md)

在較早的 4-bit 五輪合成測試中，八路共用長前綴時，首批完成時間中位數從上游的 23.718 秒降到 4.140 秒。四路獨立輸入沒有加速。原有 C++ 實驗版也能達到相近的共用前綴成績。[查看測試條件與逐輪數據](docs/research/README.md)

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

若要自行建置 Mac App，另需 Swift 6 工具鏈。執行 `bash scripts/package-macos.sh` 會在 `artifacts/` 的新目錄建立 ZIP 和校驗碼。測試方式見[桌面版建置文件](docs/development/macos.md)。

## 試跑

編譯後可以使用 `./build/lunamica local --help`。此介面和桌面版共用設定，詳見[本機啟動](docs/development/local.md)。以下範例是保留給進階實驗的原有介面。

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
