# HT35 小批路由專家的 GPU 預填

2026-12-20，Mini，Apple M4。HT35 GPU 分塊工作區以合成 MLX Q6 路由專家及 Q8 共享專家測試。兩種 2,048 列非均勻分布下，完整單層 MoE 的 GPU 時間各減少約 7.8%。每種各有 100 對，全部比原版快。測試涵蓋路由、top-k、排序、gate/up、down、共享專家和加權合併。未載入語言模型，無草稿、KV、Core ML、伺服器或外部流量。尚待 Max 的完整模型驗證。

## 實作及回退

- 預設關閉。明確設定 `LUNAMICA_MIXED_TILE=1` 和 `LUNAMICA_HT35_TAIL=1`，且 D=2048、I=SI=512、E=256、K=8 時，另外建立兩條 BM32 管線。任一建立失敗，兩條都保留原版。解除 `LUNAMICA_HT35_TAIL` 後重新初始化即可回退。
- 單一工作項目內的所有執行緒依同一個列數選擇編譯期特化。1–8、9–16、17–24 列各計算一、二、三組八列。25–32 列和共享專家保留四組。每組的 Q6 解包、FP32 矩陣乘加次序、SiLU、兩次 FP16 寫回及原始槽位不變。
- 這裡兩端都設 `LUNAMICA_FAST_MOE=1`。1,536 列以上沿用同一對 BM64 管線，只有各專家除以 64 的餘數在 1–32 時交給 BM32。256–1,535 列的 BM32 路徑也可使用實驗選項。255 列及以下不走這兩條管線。

## 數值與時間

[合成測試](ht35_tail.mm) 對 255、256、1,535、1,536、2,048 列做邊界測試，另測下表四種分布。每種均先各跑一次序列及並行編碼。兩端的專家 ID、權重、共享閘門、排序、SwiGLU 中間值、包含共享專家的原始槽位及最終輸出逐位一致。檢查所有 1–32 列尾段，包含非整齊 BF16 參數、未對齊權重及未選到專家的情形。

改動前後的 `check-lunamica.sh` 都通過 8 項。另開啟新選項執行 [路由分流](ht35_route.mm) 和 [混合專家對照](ht_moe_compare.mm) 的 `--full --fast-only`，分別有 40 與 42 筆逐位相同的檢查紀錄。路由測試重播合成槽位，未執行 Core ML 推理。

[逐輪計時](ht35_tail.csv) 來自相同執行檔、五個依序執行的獨立程序。每個程序先通過上述數值檢查，計時時用並行編碼。A 為基準，B 為新管線，配對順序交替 AB 和 BA。每筆為單次完整 MoE 的 Metal 命令緩衝區 GPU 結束減開始時間，不含主機編碼、編譯和首次載入。每對另比對最終輸出。改善率按每對的 `100 × (1 − B / A)` 取中位數。

| 分布 | 列數 | A 中位 ms | B 中位 ms | 配對中位改善 | B 較快 | 合計時間改善 |
|---|---:|---:|---:|---:|---:|---:|
| skew | 2,048 | 61.541 | 56.308 | 7.81% | 100/100 | 8.06% |
| spread | 2,048 | 62.679 | 57.474 | 7.86% | 100/100 | 7.81% |
| uniform | 2,048 | 51.396 | 51.102 | 0.42% | 35/60 | 0.53% |
| short | 512 | 25.031 | 20.026 | 20.59% | 60/60 | 20.09% |

skew 和 spread 都有 79 個專家各取 1–8 列。其餘 177 個專家，前者集中在特定尾數，後者按固定偽隨機權重分配。兩者的 BM32 尾段依 8、16、24、32 列分組，工作項目數各為 107／30／30／31 和 91／45／24／27。uniform 每個專家恰好 64 列，沒有 BM32 工作項目，五個程序中有兩個程序的配對中位數倒退。short 只有 BM32，四組各有 64／72／64／56 項。

初次試跑的 short 合成路由總數不足，由輸入檢查中止。修正後的試跑另加 spread 才固定測試內容。兩次試跑都排除，表中保留最終五個程序的全部 320 對。

## 重現

基底 `bc35760d6254d76a3eff0c794fe0ae297bc9b295`。實測的 Git blob 為 `ht_moe_tile.hpp` 的 `b4b4cd1be692b1300a50b1ccca5dfc775b091f8b`、`ht_moe_metal.hpp` 的 `e930936119c073ce4cad5842d76ed31343d5f42b` 和 `ht35_tail.mm` 的 `a51e8b03b7761574adb01d741743c50717af6cc1`。

```sh
bash scripts/check-lunamica.sh build
clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_tail.mm src/core/safetensors.mm src/core/metal_ctx.mm -framework Foundation -framework Metal -o build/ht35_tail
export MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders"
for run in 1 2 3 4 5; do
    build/ht35_tail > "build/ht35_tail-$run.csv" || exit 1
done
```

隨附 CSV 在每個程序的標準輸出最左欄加入 trial。從專案根目錄重算表格數字。

```python
import csv
from statistics import median

with open("tests/ht35_tail.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 320
for name in ("skew", "spread", "uniform", "short"):
    group = [r for r in rows if r["case"] == name]
    rounds = 20 if name in ("skew", "spread") else 12
    assert len(group) == 5 * rounds
    assert {(int(r["trial"]), int(r["round"])) for r in group} == {
        (trial, n) for trial in range(1, 6) for n in range(rounds)}
    assert all(r["first"] == "AB"[int(r["round"]) % 2] for r in group)
    a = [float(r["base_ms"]) for r in group]
    b = [float(r["tail_ms"]) for r in group]
    gain = [100 * (1 - y / x) for x, y in zip(a, b)]
    print(name, median(a), median(b), median(gain), sum(g > 0 for g in gain), 100 * (1 - sum(b) / sum(a)))
```
