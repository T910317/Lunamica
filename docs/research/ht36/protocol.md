# HT36 測量方法

這是 Apple M4 Max 128 GiB 的隔離實驗。程式基準為 [v0.2.0-alpha.2](https://github.com/T910317/Lunamica/releases/tag/v0.2.0-alpha.2) 隨附的 `mometal` 後端，macOS 27.3，原始碼為 `bdf14a3d2e71c40471dfca11d160ba99311e2297`。一般 App 和 `lunamica local` 仍限定 Qwen4 MoE。本文的小模型不在該版支援清單內。

## 模型

| 簡稱 | 本機資料夾對應的模型名稱 | 設定檔的模型類型 | 實驗範圍 |
| --- | --- | --- | --- |
| 0.8B | mlx-community/Qwen3.5-0.8B-4bit | qwen3_5 | GPU、Core ML、MLX-LM |
| 4B | yachen4ever/Qwen3.8-4B-Distill-Heretic-Abliterated-MLX-4bit | qwen3_5 | 兩個引擎條件均關閉生成式單列核心，另做 MLX-LM 對照 |
| 1.2B | lmstudio-community/LFM2.5-1.2B-Instruct-MLX-8bit | lfm2 | 僅 MLX-LM。原生載入失敗 |

只讀取測試當時已有的權重。名稱取自本機副本，未驗證發布者或上游版號。兩份 Qwen 是 Dense，使用 4-bit affine、每 64 個元素一組。HF4 由引擎從相同來源權重重編碼前饋層，會改變數值表示。兩條路徑的差異包含排程、搬移、精度、GPU 與 Core ML 重疊等因素。沒有量到實體 ANE 使用率。不可把整個差額歸給 NPU，也不可把這組比較視為 HT35 的 MoE 分塊測試。

## 如何重建輸入與計時

使用已授權的本機模型與已建置的同版原始碼。只在隔離目錄執行，每次只啟動一個負載。不下載任何權重。用 `inputs.py` 產生合成請求，沒有真實提示或使用者紀錄。以下在倉庫根目錄執行。

```sh
D=docs/research/ht36
python3 -B "$D/inputs.py" cold --seed 9851 --format answer
python3 -B "$D/inputs.py" cold --seed 9851 > cold.json
c++ -std=c++20 -O2 -flto=thin -mmacosx-version-min=15.0 -Isrc "$D/token_ids.cpp" \
  build/libmometal_host.a -framework Foundation -framework CoreFoundation -o token_ids
python3 -B "$D/inputs.py" cold --seed 9851 --format text | ./token_ids "$MODEL" > cold-ids.json
```

在 Bash 中將 `BIN`、`MODEL` 與 `PACK` 指向已驗證的後端、模型目錄與該模型專用的實驗包目錄。關閉 ANE 單拷貝、推測解碼與外掛，無 SSD 快取。KV16，總長度上限 65,536。兩次進程不可重疊。

```bash
common=(--no-ane-share --no-loop --no-dflash --mtp off --no-pld --kv-bits 16
        --effort none --no-keep-warm --max-seq 65536)
gpu=(--ane-models off)
hf4=(--ane-models "$PACK" --ane-tag hf4 --ane-rows 256 --ane-conv4d)
export MOMETAL_NO_BINARCHIVE=1
# Set only for the original 4B workaround in both arms. Unset for 0.8B.
if [[ "$SIZE" == 4B ]]; then export MOMETAL_HAND_D1=1; else unset MOMETAL_HAND_D1; fi
"$BIN" bench "$MODEL" --synthetic --prompt-tokens 8192 --gen-tokens 192 --temp 0 "${common[@]}" "${gpu[@]}"
"$BIN" bench "$MODEL" --synthetic --prompt-tokens 8192 --gen-tokens 192 --temp 0 "${common[@]}" "${hf4[@]}"
```

先建好 HF4 包並做短題暖機。計時不含首次建包與模型載入。比較合成序列時按輸入長度各跑三對。0.8B 依序先測 HF4、GPU、HF4，4B 順序相反。128、176、512、2,048、8,192 五點各產生 192 個 token，其餘各產生 64 個。跨長度只比較預填。另開 `MOMETAL_PROFILE=1`，同模型每個長度取一次，產生 8 個 token，彙整各區塊的 Core ML 列數。額外測 175。計時時關閉追蹤。`pairs.csv` 同長度三筆共用一個追蹤結果，不能當成三次裝置量測。

長文以同一組旗標執行 `serve`，限制在 loopback，別名 `ht36`。每一組重開並確認模型及後端，透過串流聊天 API 依序送 ping、cold、follow、decode0、decode1。測試題使用 9851 至 9856 六個 seed，輪替 GPU、HF4 與 MLX-LM 順序。1.2B 只跑前三個。追問換問題但重複同份文件。查表要求原樣回答、正確停止、沒有額外文字。兩題自由寫作只檢查輸出長度。首字從送出 HTTP 至第一個非空內容，解碼取首尾可見內容之間的時間，192 個 token 算 191 個間隔。

可用以下選配工具做單題功能核對。請在已建好的隔離環境執行，只限可信的本機模型。這個命令不含暖機，請勿拿單題計時直接與六輪中位數比較。

```sh
python3 -B docs/research/ht36/reference.py "$MODEL" < cold-ids.json
```

原生對照用 Python 3.12.16、mlx-lm 0.32.2、mlx 0.33.0、mlx-metal 0.33.0，限制離線且關閉自訂遠端程式。Qwen 以相同來源編譯的分詞器產生 ID，另比較原生模板。LFM2.5 採用自身的原生模板。用 `mlx_lm.stream_generate`，溫度 0，每題重算，不重用快取。從已分詞的 ID 開始計時，未經 HTTP。輸出時間只作原生參考。不可用兩種計時範圍宣稱端到端勝負。

## 哪些資料能驗算

`verify.py` 重算配對、速度、逐次命中、完整長度與正確數。數值來自已完成的量測，離線重算無法證明特定硬體有執行。若要重做答案檢查，需要重新載入相同的權重和引擎。原始機器日誌與模型不隨研究文件發布。

## 研究版複測

用同一個研究版 `a156483d866c967c57ec1a07c83d3aea6a522f30` 的後端，單獨開關三個實驗選項。這些旗標不在發行版。使用研究版與相同版本的著色器。每個進程獨立，設定只限當次命令。

| 項目 | 啟用方式 | 驗證 |
| --- | --- | --- |
| 4B 單列投影 | 研究分支已補上缺少的角色，取消 `MOMETAL_HAND_D1` | 原有錯誤建置在第一個解碼步驟失敗。用七種合成長度與相同 ID 重試 |
| 0.8B 遞迴權重 | `LUNAMICA_HT36_ALOG_BF16=1` | 不開時拒絕把 F32 當 BF16 使用。啟用時僅轉記憶體中的 A_log，採最近偶數捨入。這是有損轉換，未實作原精度 F32 著色器 |
| 回覆停止 | `LUNAMICA_HT36_DENSE_EOS=1` | 檢查分詞器聲明與特殊 token 對應，把唯一的訊息結束符加入已知停止清單。保持既有停止符，不對回答做 trim |
| 文件斷點 | `LUNAMICA_HT36_DENSE_PARTS=1` | 僅作用於 Dense 模型的 OpenAI 聊天格式。不會自動把 user 文字片段的標記升級成整則訊息的標記。明確要求保留的訊息仍保留 |

`layers.csv` 是額外的兩份加計量程式碼建置取樣，僅供定位。兩份都在每層輸入與最後一層輸出複製最後一列，差異是是否處理 F32 的 A_log。比較對象為同 ID 的 MLX-LM，用 2,048 個 token 分段，逐層比較殘差向量。相對誤差定義為兩向量差的 L2 範數除以參考向量的 L2 範數。首步 token 另外比對正常版。沒有把觀測用程式的速度混入基準。

`dense.csv` 沿用六組 0.8B 長文，開啟轉換及停止符號。兩個 decode 欄位是 192 個 token 的 191 個間隔秒數。`retest.csv` 為研究版重跑兩顆模型的 176、256、384、512、8,192 合成點，各三對。開啟停止符，0.8B 同時啟用轉換。4B 不再用單列繞行。不能把它和舊版數字混在一起算成六輪。

### 四路與改稿

用 [原始合成題產生器](../alpha1/inputs.py) 的 `cases("bursts", seed)` 前十二題，每輪四份文件，每份文件換問題共三輪。相鄰請求預定相隔 25 毫秒，等四份全部回覆後再換問題。整組從釋放第一輪到最後回覆關閉。引擎按它的排程執行，並非四個核心同時解碼。520 與 100 列對照各自替換產生器的 530 列參數。

只在文件末端的換行後切開。兩段均為同一則 user 訊息中的 text。只有第一段加 `"cache_control":{"type":"ephemeral"}`。分詞器工具帶第二個參數時，以 UTF-8 位元組數檢查分段前後 ID 相同，並在標準錯誤輸出第一個斷點。回讀 API 的輸入長度和快取命中。完整重問相同問題的情形不計入追問命中。

四路主對照採 4B、HF4、131,072、`MOMETAL_HAND_D1=1`，停止符旗標未開。其餘完全相同，單獨切換片段保留。9851 先關後開，11627 先開後關，20077 先關後開。後兩組使用新數字，但不是新模板。三個條件均未開 SSD。純 GPU 額外一對使用修正後的原生解碼，開啟停止符。各自只比組內差異。

`cache.csv` 中 base 為已發行後端，r2 為研究版。mark 代表有文件標記，scoped 代表啟用了實驗性的片段處理。prefix_tokens 是四份文件前綴長度之和。time0 至 time2 是三輪各自耗時，hit1、hit2 是各輪命中幾份文件，correct 是整組嚴格通過數。所有輪次都檢查第一輪零命中，以及命中時長度等於該份文件斷點。

### 品質

以 HT35 的 [12 題合成回歸](../../../benchmarks/lunamica/ht35_fresh.py) 測試既有模型。每題使用不同前綴，輸入約 16K。僅測 API 產生的工具名稱和參數，從未向外部執行。工具的 required 和 auto 分開跑。MLX-LM 原生對照只測八道純文字，不能把未測的工具列為零分。表格以 1 表示通過、0 代表未通過，http400 代表介面拒絕，空白表示這組沒測。`quality.csv` 中 orig 和 r2 使用 required，auto 額外列出研究版自動選工具。第一題零命中，後續三題共用 331 個工具前綴 token。coldauto 在每題前重開後端，確保沒有命中。兩個分數分列。此題組已知，無法推算一般任務的正確率。

重建其中一個文件請求時，可在倉庫根目錄執行下列命令。它只把合成資料寫到標準輸出。

```bash
D=docs/research/ht36
python3 -B "$D/documents.py" --lane 0 --turn 1
offset=$(python3 -B "$D/documents.py" --lane 0 --turn 1 --format offset)
python3 -B "$D/documents.py" --lane 0 --turn 1 --format text | ./token_ids "$MODEL" "$offset"
```

檔案名稱僅作辨識，三個主測模型的單一權重分片 SHA-256 如下。供持有合法副本者在本機核對。

- 0.8B 為 `f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e`
- 4B 為 `ce5a70fa86c09f709a662c656e5a171bacc2aac2c5e4717d96336ff10cf7c000`
- 1.2B 為 `8c3f09f8d1d5739464d8c6b8a321f68f7fa7fe51f8fb11adf104ff637b50a58f`


## 其他架構的探索

兩個額外的現有模型皆宣告 `gemma4`。本次測試時，App 入口和內附後端都無法載入。使用同一個隔離 MLX-LM，以模型自己的聊天模板跑純文字。每份權重、每個 seed 重新開程序，先測兩個短題，才讀清冊。因為是不同的模型、精度與模板，不用這個結果排名引擎。

| 樣本 | 測試用版本 | 檔案資料量約 |
| --- | --- | ---: |
| Gemma E2B | nightmedia/gemma-4-E2B-Deckard-ShiningValiant3-BF16 | 10.25 GB |
| Gemma E4B | nightmedia/gemma-4-E4B-it-The-DECKARD-Expresso-Universe-HERETIC-UNCENSORED-Instruct-mxfp8-mlx | 8.83 GB |

[MLX-LM 三輪資料](other.csv) 採用 seed 9851 至 9853，沿用相同查表文字與兩份寫作。輸入約 36.7K，生成欄只採滿 192 個 token 的回覆。[八道純文字題](other-text.csv) 另含 LFM2.5 1.2B。這三份都沒有測工具或視覺，也沒有測原生加速。實際記憶體用量要另量，檔案大小不能代替記憶體預算。
