# 在 Apple Silicon 重跑 Gemma 4 E2B 文字對照

研究版只讀本地檔案，請自行準備有權使用的權重、MLX 環境、CMake、Apple 命令列工具與 Rust。這批權重的本機名稱是 `nightmedia/gemma-4-E2B-Deckard-ShiningValiant3-BF16`，未驗證發布者。兩端共用相同的衍生權重與 MLX GPU 函式庫。「原生」指獨立執行的 MLX-LM。比較涵蓋分詞、模板、載入、運算圖、KV 和逐步解碼。無法用來比較兩套獨立的 GPU 核心。

## 建置與回退

預設建置保留原有依賴，可以執行 `lunamica inspect MODEL`。執行 E2B 需另建含 MLX C++ 的版本。實測為 M4 Max 128 GiB、macOS 27.3、Python 3.12.16、mlx 0.33.0、mlx-metal 0.33.0、mlx-lm 0.32.2。請確保標頭、動態函式庫和 Metal 資源來自同一份安裝。

在專案根目錄用 Bash 執行。先把 MODEL 指向本機模型目錄，PY 指向獨立 MLX-LM 環境的 Python。

~~~bash
set -eu
test -d "$MODEL"
test -x "$PY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
MLX_ROOT="$("$PY" -c 'from pathlib import Path; import mlx.core as mx; print(Path(mx.__file__).resolve().parent)')"
test -f "$MLX_ROOT/include/mlx/mlx.h"
test -f "$MLX_ROOT/lib/libmlx.dylib"
cmake -S . -B build-e2b -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DLUNAMICA_RUST=ON -DMOMETAL_ENABLE_LTO=OFF -DLUNAMICA_MLX_ROOT="$MLX_ROOT"
cmake --build build-e2b --parallel 4 --target lunamica ht36_gemma \
  test_model_catalog test_gemma4_tokenizer test_gemma4_requests
ctest --test-dir build-e2b -R '^lunamica_test_' --output-on-failure
build-e2b/lunamica inspect "$MODEL"
build-e2b/lunamica --profile off run "$MODEL" --temp 0 --max-seq 65536 \
  --prompt '只回覆一個阿拉伯數字。三加四等於幾？' --max-tokens 12
~~~

一般建置會記住 MLX 的本機載入位置。若另用 `LUNAMICA_PORTABLE=ON`，須將可信任的同版 MLX lib 目錄連到執行檔旁邊名為 mlx 的位置，保留其中的 metallib。研究程式與正式 App 分開。移除額外環境變數並使用前一份建置即可回退。

## 各自建立輸入

設定批次一、貪婪解碼、BF16 KV、2,048 步預填分塊、無跨題重用，停用思考、草稿與工具。MLX-LM 套原生聊天模板，C++ 端獨立組合文字格式，用輸入 ID 解碼回讀。兩邊各自接收同一份 messages。使用者內容若恰好是控制標記，Lunamica 保留一般文字，列為獨立差異。

~~~bash
D=docs/research/ht36-loader
OUT="$(mktemp -d)"
"$PY" -B "$D/compare.py" --seed 36129821 > "$OUT/requests.jsonl"
"$PY" -B benchmarks/lunamica/ht36_gemma_ref.py "$MODEL" \
  < "$OUT/requests.jsonl" > "$OUT/reference.jsonl"
LUNAMICA_HT36_GEMMA_PIPELINE=1 build-e2b/ht36_gemma "$MODEL" \
  < "$OUT/requests.jsonl" > "$OUT/candidate.jsonl"
"$PY" -B "$D/compare.py" --seed 36129821 "$OUT/reference.jsonl" "$OUT/candidate.jsonl"
LUNAMICA_HT36_GEMMA_PIPELINE=1 build-e2b/ht36_gemma "$MODEL" --controls </dev/null
"$PY" -B "$D/verify.py"
~~~

compare.py 不把正解寫進請求。它會核對停止、歷史反序與 1、7 步截停，並分列逐字、結構和引擎差異。JSONL 含逐字輸出和 ID，請留在測試環境。verify.py 只重算公開的合成資料摘要。MLX-LM 的 generate_step 允許先送下一步，主機拿到 ID 才記時間，收尾同步生成串流。Lunamica 的可選佇列只在位置和輸入 ID 吻合時採用。丟棄時等待已提交的工作完成。

## 測速條件

每一端在新程序載入，不清系統檔案快取。先跑 c13 的 64 步暖機，再重設狀態。每組有獨立的 16 題加四項控制。速度組用 compare.py 的 --speed 產生暖機和正式 c13，兩個結果檔也加 --speed 比對。每臂單獨載入與退出。十二對中各六對先跑 A 和 B，按 Python random.Random(seed) 打散原始六組 AB、BA 交替的順序。單次命令只驗當次結果。

- 接到題目開始計時，包含編碼。第一個 ID 與第一段可見文字分開記錄。完整時間含文字解碼和收尾，排除 JSON 序列化、程序啟動與載入。
- 主要速率為 63 除以第 64 與第 1 步的秒差。每對須有相同輸入和前 64 步，零跨題命中，無提前終止。以 B/A 比值的中位數比較，按順序分層取樣 10,000 次，種子 36，取排序後第 250 和第 9,751 筆。下界大於 1.05 或上界小於 1/1.05 才稱相應一端超過 5%。結論限該題和該段。
- 長文首字每題一次，無法外推穩定優勢。固定重播另表呈現。先餵 n 個 ID，每步都餵已知 ID、等待單次選字，無提前送出。追加 127 個輸入。每個長度以 Python random.Random(8161+n) 依序取 n+126 個 1024..216000 的整數，前置一個 2。先跑舊寫入、分頁、同步 MLX-LM，再反向，每臂用 301 個輸入暖機。舊寫入是開發中的逐次拼接原型，未另發可執行檔。

## 對照來源

架構背景見 [Google Gemma 4 模型卡](https://ai.google.dev/gemma/docs/core/model_card_4) 與 [Gemma 4 模型文件](https://huggingface.co/docs/transformers/model_doc/gemma4)。本機參考程式為 [MLX-LM](https://github.com/ml-explore/mlx-lm) 的指定安裝版本，使用其中的 Gemma 4 文字模型與 generate_step。數值及耗時均來自同機實測，未引用模型卡跑分。
