# HT35 固定 token 解碼對照

`mometal eval-ppl` 會逐步送入固定 ID，但總時間含全詞表 CPU 評分。`bench` 會把上一步預測餵回模型。這個獨立測試使用相同的 `mi::RuntimeContext::load_model`，讓每個版本都執行完全相同的前綴和單列解碼序列。預測遇到 EOS 仍送入檔案中的下一個 ID。無伺服器、外部請求、文字解碼、草稿、PLD 或快取還原。

## 建置及離線檢查

在同一版原始碼根目錄以 Apple Silicon、macOS 15 以上建置。每次更改核心後先重建靜態庫。

```sh
bash scripts/check-lunamica.sh build
bash benchmarks/lunamica/build_ht35_replay.sh build
python3 -B -m unittest discover -s benchmarks/lunamica -p test_ht35_replay.py
python3 -B benchmarks/lunamica/ht35_replay.py --check-only --synthetic 8321 --prefix-len 8192
```

編譯腳本自動跑 `--self-test`，用會持續預測 EOS 的替身檢查控制流程。另有離線測試檢查輸入界限、分段、輸出遮蔽和派送證據。以上均不會載入模型。若移到另一台同架構 Mac，需帶同版的 `build/ht35_replay`、`benchmarks/lunamica/ht35_replay.py` 和 `shaders/`。若沒有內嵌 metallib，將 `MOMETAL_SHADER_OVERRIDE_DIR` 指向該機器同版的 `shaders` 絕對路徑。

## 固定輸入

- `--tokens-file` 預設讀取有號 little-endian int32，無標頭。也能用 `--format csv` 讀取單行逗號分隔的十進位 ID。上限 50,000 個非負 ID，實際詞表上限在模型載入後檢查。前 `--prefix-len` 個 ID 一次預填，其餘每個 ID 各自呼叫 `forward_greedy`。例如 8,321 個 ID 和 8,192 個前綴會產生 129 個單步測量。
- 使用同一個模型的 tokenizer 預先產生合成題的整數序列 `ids`，一次固定前綴和後續 ID。可在本機用 `Path(path).write_bytes(struct.pack("<%di" % len(ids), *ids))` 寫入受控位置。也可把既有 CSV 直接送進測試。避免把 ID 檔提交版本控制，ID 可以還原文字。
- 不需要檔案時可用 `--synthetic 8321` 代替 `--tokens-file`。這是固定數列，專家分布和自然語言不同。所有模式都能附加 `--check-only` 先讀回整數數量和標準化後的 SHA-256。程式不自行保存 ID 檔。
- 若要單獨量首個 decode 與後四段 32 步，準備前綴長度加 129 個 ID。分段從第 2 步開始，保留最後不足一段的部分。

## 獨立真機對照

以下是重現指令。只在已授權、確認空閒的推理主機執行。以本機隔離目錄設定 `MODEL`、`PEFT`、`ANE`、`IDS`，並提供已驗證的 `PLAN`，例如 `split/2048/1/7:12@3` 僅為格式範例。路由計畫必須有實際命中的專家。一般 Core ML 投影與路由專家包都應先備妥。一般投影的 `--ane-rows` 需與已有包一致，例如 256 或 512，跟 HT35 的總容量分別指定。

```bash
umask 077
export MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders"
args=(--bin build/ht35_replay --model "$MODEL" --peft "$PEFT"
      --ane-models "$ANE" --ane-rows 512 --context 196608
      --tokens-file "$IDS" --prefix-len 8192 --segment 32)
runs=(off "$PLAN" "$PLAN" off)
for i in 0 1 2 3; do
    python3 -B benchmarks/lunamica/ht35_replay.py "${args[@]}" \
        --ht35 "${runs[i]}" > "build/ht35-replay-$i.json" || exit 1
done
```

每次啟動新程序，以相同原生混合 6/8-bit affine g64、輸出 PEFT、KV16 及原有環境開關測量。不保證檔案系統和管線快取冷啟動。程式保留既有加速選項，ANE 兩臂若未設定就都開啟混合分塊、FAST_MOE 和共享專家。它在子程序停用 dump、逐層 profile、自訂 chunk 和本機自動建包模式，啟用 `MOMETAL_QWEN4_ANE_PROFILE=1` 核對完成數。純 GPU 對照另指定 `--ane-models off --ht35 off`。既有 pack 預檢失敗會停止，避免把路由包準備混入測量。

## 如何判讀

- 比對各臂的 `stream_sha256`、`binary_sha256`、`flags`、`prefix_len`、`context` 和步數，並另核對相同的權重、PEFT 與投影包。雜湊只涵蓋整數流和執行檔。
- `load_ms` 包含 RuntimeContext 和模型載入，不含程序啟動及事前檢查。`prefill_ms` 含前綴最後一個位置的預測。`first_decode` 是送入第一個固定後續 ID 的模型呼叫。`later_segments` 與 `decode` 為逐步牆鐘時間的加總，沒有 HTTP、分詞、採樣、列印或品質指標。原生 `native_ms` 來自 StepStats，預填的混合執行時間可能含事件等待，不可與牆鐘時間相加。
- `dispatch.projections` 為預填期間完成的 Core ML 投影。HT35 還核對 ready、批次完成、實際評估、回填或影子比對、工作項及保留的 GPU 列數。只計實際有執行的層至 `dispatched_layers`。零派送、缺批次結尾或步數不符都會失敗。這些計數反映預填，不代表單步解碼也派給 ANE，亦不證明實體 ANE 利用率。
- 一次只輸出一份彙總 JSON 至標準輸出。原生日誌只在程序記憶體內解析，不回印輸入、文字、預測 ID 或 logits。未獲真機與效能數據前，不由離線測試推論速度。
