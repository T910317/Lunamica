# HT35　BM64 尾段與 down 投影重用

2026-12-20，Mini，Apple M4。這項測試以 2,048 列、256 個路由專家、top-8、D=2048、I=SI=512 的單層合成 MoE 比較 GPU 時間。涵蓋路由、排序、Q6 gate/up 和 down、Q8 共享專家與最後加權。兩端都使用 BF16 量化參數、FP32 矩陣乘加和原有 FP16 寫回。未讀語言模型權重，無草稿、KV、Core ML 或服務，也沒有量測記憶體控制器流量。

## 開關

A、B 都開啟 `LUNAMICA_MIXED_TILE=1`、`LUNAMICA_FAST_MOE=1`、`LUNAMICA_HT35_TAIL=1`。B 另外設定 `LUNAMICA_HT35_WIDE=1`。一般程式只提供合併版，預設關閉。移除 WIDE 重新初始化即可回退。若 BM64 不可用或選用管線建立失敗，維持原有選擇。成功初始化的訊息包含 `HT35 routed BM64 wide ready rows=1 paired_down=1`。

- rows 依單一工作項目中的有效列數挑選編譯期特化。33–40、41–48、49–56 列分別拿五、六、七個八列片段。57–64 列保留八個片段。原先的 1–32 列仍由 TAIL 處理。
- pair 讓同一個 SIMD 在路由專家的 down 投影一次負責相鄰的兩組八個輸出，共用中間值片段。第二組讀下一組八列權重。主機仍派出 D/32 組，超過 D/64 的組直接返回。每個活躍組的暫存空間從 8 KiB 增到 16 KiB。只有路由專家重用輸入，沒有改變累加順序。
- both 合併兩項。rows 與 pair 的單獨模式只供 [測試程式](ht35_wide.mm) 分辨各項效果。

## 測法

每個執行程序都以相同的合成輸入檢查 1,535、1,536、2,048 列，涵蓋每種 1–64 列的路由尾數與空桶。序列及並行編碼都逐位比較路由 ID、權重、共享閘門、排序、SwiGLU 中間值、原始槽位及輸出，驗證沒有越界。每個分布在上述檢查後才進入計時，逐對再核對最終輸出。

skew 與 spread 都有 79 個專家負責 1–8 列，前者有固定大桶，後者用非均勻的偽隨機權重分配。能減少計算的 33–56 列工作項目分別有 22/227 和 54/238。uniform 全部為 64 列，只有 pair 可減少輸入讀取。enriched 刻意提高可縮減的工作項目到 224/320，僅作機制驗證。這些比例為合成設計，尚未在 Max 上確認真實分布或端到端效能。

[逐輪資料](ht35_wide.csv) 取自同一份最終執行檔。早期分開開發的兩個版本只做初篩，沒有混入。十一個獨立程序依序執行，前九次依 both、rows、pair，再 pair、both、rows，再 rows、pair、both。最後另跑兩次 both。每程序的 skew 和 spread 各 16 對，另兩組各 8 對。每對先後交替 AB、BA。每次測量一個並行編碼命令緩衝區的 GPU 起訖差，排除初始化、主機編碼和編譯。以每對 `100 × (1 − B/A)` 取中位數。

| 版本 | 分布 | A 中位 ms | B 中位 ms | 配對中位改善 | B 較快 | 合計時間改善 |
|---|---|---:|---:|---:|---:|---:|
| rows | skew | 53.933 | 53.260 | 1.16% | 38/48 | 1.23% |
| rows | spread | 55.840 | 54.379 | 3.04% | 42/48 | 2.86% |
| rows | uniform | 49.954 | 49.307 | 0.68% | 14/24 | 0.79% |
| rows | enriched | 59.866 | 52.659 | 11.67% | 24/24 | 12.00% |
| pair | skew | 54.062 | 52.692 | 2.89% | 44/48 | 2.79% |
| pair | spread | 56.192 | 54.863 | 2.20% | 44/48 | 2.67% |
| pair | uniform | 49.518 | 47.062 | 4.49% | 24/24 | 4.79% |
| pair | enriched | 59.492 | 57.632 | 3.66% | 22/24 | 3.10% |
| both | skew | 57.095 | 54.358 | 4.54% | 78/80 | 4.47% |
| both | spread | 58.232 | 54.740 | 5.13% | 80/80 | 5.35% |
| both | uniform | 51.043 | 48.429 | 4.08% | 40/40 | 4.83% |
| both | enriched | 60.826 | 52.034 | 14.78% | 40/40 | 15.21% |

兩種非均勻分布的整層中位改善為 4.54% 和 5.13%，因此保留獨立且預設關閉的合併開關。刻意提高短尾段比例的 enriched 測例不能代表一般工作量。兩端均開啟 TAIL，表中百分比只計算額外改善，不能直接與先前測試相加。

## 重現

由 `13d6d6c45a1eba9fe555428c330f6fb07276c50d` 加本次變更建立。實測檔案的 Git blob 分別為 `ht_moe_tile.hpp` 的 `d5cb4910cbc2a9043750c0662bc2abce435b3535`、`ht_moe_metal.hpp` 的 `c2bb3008c1ac843424ef9253e1bf0251c9725198` 和測試的 `3f7dba276594ebde2f9d7e12c28d2f1417f81782`。

```sh
mkdir -p build-wide
clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_wide.mm src/core/safetensors.mm src/core/metal_ctx.mm -framework Foundation -framework Metal -o build-wide/ht35_wide
export MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders"
for trial in both-1 rows-1 pair-1 pair-2 both-2 rows-2 rows-3 pair-3 both-3 both-4 both-5; do
    case "$trial" in
        rows-*) set -- rows ;;
        pair-*) set -- pair ;;
        *) set -- ;;
    esac
    build-wide/ht35_wide "$@" > "build-wide/$trial.csv" || exit 1
done
```

在每筆標準輸出的最左側加上 mode 和 trial 即為隨附 CSV。可在根目錄重算。

```python
import csv
from statistics import median

with open("tests/ht35_wide.csv") as f:
    data = list(csv.DictReader(f))
assert len(data) == 528
for mode in ("rows", "pair", "both"):
    for case in ("skew", "spread", "uniform", "enriched"):
        rows = [r for r in data if r["mode"] == mode and r["case"] == case]
        a = [float(r["base_ms"]) for r in rows]
        b = [float(r["candidate_ms"]) for r in rows]
        v = [100 * (1 - y / x) for x, y in zip(a, b)]
        print(mode, case, median(a), median(b), median(v), sum(g > 0 for g in v), len(v), 100 * (1 - sum(b) / sum(a)))
```
