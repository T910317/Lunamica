# HT35 Core ML 計畫與合成輸出比對

在 Apple Silicon、macOS 15 以上及對應 SDK 使用。從專案根目錄執行下列指令。`MODEL` 指向一份本機的 `.mlmodelc`、`.mlmodel` 或 `.mlpackage`。後兩者會由 Core ML 編譯到暫存位置，結束時清理該次編譯產物。已編譯的輸入套件由呼叫者保留。

```bash
work="$(mktemp -d)"
src=benchmarks/lunamica
swiftc -O -parse-as-library -target arm64-apple-macosx15.0 \
  "$src/ht35_compute.swift" -o "$work/ht35_compute"
"$work/ht35_compute" "$MODEL" > "$work/plan.json"
```

預設只載入 `.cpuAndNeuralEngine` 計算計畫。標準輸出為一份 JSON。報告可能含檔名、圖內符號與系統錯誤描述，分享前須檢查。在已獲准使用的隔離時段，確認沒有其他實驗後，再選用預測比對。

```bash
"$work/ht35_compute" "$MODEL" --compare --warmup 2 --runs 5 > "$work/compare.json"
```

## 以獨立程序核對整機活動

分兩次指定同一份本機 routed expert 套件、暖機次數及正式次數。每個程序的計算計畫和模型使用同一組設定。`--only cpu` 使用 `.cpuOnly`，`--only ane` 使用 `.cpuAndNeuralEngine`，後者仍允許 CPU。這兩種模式不能與 `--compare` 合用。

```bash
"$work/ht35_compute" "$MODEL" --only cpu --warmup 10 --runs 1000 > "$work/cpu.json"
"$work/ht35_compute" "$MODEL" --only ane --warmup 10 --runs 1000 > "$work/ane.json"
```

每次預測都改動按名稱排序的第一個輸入。第一個純量從 1/16384 開始逐次累加 1/16384，其他最多 2048 個位置依固定序列更新。暖機也會推進序列。相同參數下，兩次執行應得到相同的 `trial.last_input_sha256`。單獨模式用於確認工作量及活動，固定輸入的數值誤差另用 `--compare`。

- `trial.compute_units` 與 `plan.compute_units` 應一致。`warmup_ms` 列暖機樣本。`samples_ms`、`median_ms`、`sum_ms` 只計正式的同步預測。
- `trial.start_uptime_ns` 到 `end_uptime_ns` 使用 `DispatchTime.now().uptimeNanoseconds`，對應正式區段的 `wall_ms`。可以按同一單調時鐘對齊外部量測。這段包含變更輸入、逐值檢查及輸出雜湊的 CPU 開銷，排除載入、暖機和最後一次的輸入雜湊。整機活動可能含其他工作，兩組都需另外記錄閒置背景。
- 每輪核對非空、有限且至少有一個非零值。`trial.all_finite` 表示檢查通過。`trial.outputs` 列最後一次的形狀、型別、數量及最大絕對值。`last_output_sha256` 為最後一次的輸出摘要。輸入與輸出各依名稱順序串接有效元素的原始位元組，略過補齊空間。
- `trial.distinct_outputs` 是正式樣本中相異的輸出摘要數。少於 `--runs` 時回傳結束碼 3，請檢查是否固定輸出或變動被捨入。這項檢查本身無法判定快取或硬體活動。若輸出本來就可能重複，改用 `--compare`。

## 如何讀結果

- `available_devices` 列本機可用的裝置。`plan.operations` 逐項列出圖內位置、操作、輸出、支援裝置 `supported` 和偏好裝置 `preferred`。`cpu_preferred_despite_ane_support` 是支援 ANE 但偏好 CPU 的項目數。缺少裝置資訊時 `preferred` 為 `unknown`，`supported` 為 `null`。
- `plan.placement` 描述計畫。`cpu_only_plan` 表示所有項目都偏好 CPU。`cpu_preferred_with_unknown` 另有無法判讀的項目。`ane_preferred` 至少一項偏好 ANE 且未看到 CPU 偏好。`mixed_cpu_ane` 同時看到兩者。搭配 `preferred_counts` 看未知項目數。`unknown` 代表沒有可用偏好。`incomplete` 和 `unsupported_paths` 標示沒有可查操作或部分圖無法讀取。
- `estimated_cost_weight` 為 Core ML 的相對成本估計。API 未提供、舊式神經網路層或無效值記成 `null`，另計入 `missing_cost_count`。`estimated_cost_weight_by_preference` 只加總有估算值的項目。遍歷範圍包括 Core ML 回傳的所有函式、巢狀區塊及管線子模型。不同分支可能互斥，成本加總不能當成執行時間、占比或單次呼叫的實際路徑。
- **這支工具無法測量 ANE 硬體使用率。** 支援清單、偏好裝置、成本與耗時都無法證明執行時的分派或回退。兩組時間有差也可能同為 CPU 計畫。

## 預測比對的範圍

`--compare` 針對預設函式、無狀態的浮點 `MLMultiArray` 輸入與輸出，接受 FP16、FP32 和 FP64。輸入需有正值形狀。明示多種形狀或變動範圍時停止。未列範圍時採模型宣告的形狀。依輸入名稱排序，以 35 起算逐欄固定種子，產生範圍在 −0.125 至 0.125 之間、FP16 可精確表示的數值。兩組重用同一份輸入。

先執行 `.cpuOnly`，再執行 `.cpuAndNeuralEngine`。預設各暖機 2 次、正式 5 次。`--warmup` 允許 0 至 1000，`--runs` 允許 1 至 1000。`comparison` 內每組的 `warmup_ms`、`samples_ms` 是同步 `prediction` 的逐次毫秒數。`median_ms` 只計正式樣本，排除載入、準備輸入和誤差計算。單次固定次序會受快取、溫度與背景負載影響。

`comparison.outputs` 逐欄比較兩組最後一次正式預測，按邏輯形狀處理不同記憶體步幅。記錄非有限值對數、不同的有限值對數、CPU 最大絕對值、最大與平均絕對誤差。誤差只統計有限值對。每次比對一個輸出，需另備兩份 FP64 暫存陣列。回傳成功只表示可完成檢查，請另按目標模型的精度標準判讀。此測試不涵蓋完整 MoE 路由、文字品質或端到端速度。

| 結束碼 | 意義 |
|---|---|
| 0 | 成功取得計畫，若要求比對也已完成。仍可能只偏好 CPU |
| 1 | 編譯、讀取、預測或 JSON 錯誤，參照 `failed_stage` 和 `error` |
| 2 | 模型結構或所要求的合成比對不支援，參照 `reason` |
| 3 | 輸出缺失、形狀或型別不合、數值或差值非有限，或單獨模式出現全零或重複輸出 |
| 64 | 參數或檔案類型有誤 |

## 重現測試

以下檢查不載入模型，涵蓋裝置偏好分類、不同步幅、非有限值、形狀、型別及 2000 個不同的 FP16 序號。

```bash
swiftc -parse-as-library -target arm64-apple-macosx15.0 -D HT35_OFFLINE_TEST \
  "$src/ht35_compute.swift" "$src/ht35_compute_offline.swift" -o "$work/offline"
"$work/offline"
```

下列選用整合測試以 Python 3 標準函式庫在暫存目錄產生一份微型 FP16 套件。`--compare` 兩組各跑 1 次暖機、2 次正式預測。`--only` 兩組各跑 1 次暖機、3 次正式預測。測試另以 Python 重算最後一份輸入的雜湊，核對計畫、計時、非零輸出與誤差。

```bash
python3 -B "$src/ht35_compute_check.py" "$work/ht35_compute"
```
