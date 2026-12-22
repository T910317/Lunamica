# HT35 單列解碼的專家輸出投影

2026-12-20，Mini，Apple M4。合成混合 Q6 路由及 Q8 共享專家，affine g64，BF16 的比例和偏移量。未載入語言模型或草稿，未使用 KV、Core ML 或服務。執行角色為 HT35 的 GPU 路由實作者。

**維持預設關閉。** 同一組 32 次輪換專家的完整單層 MoE，256 執行緒的配對中位時間縮短 1.93%，100 輪只贏 58 輪。單測同樣輪換的 down 投影時，256 執行緒累計慢 1.18%。這些觀察無法推論完整模型的解碼速度或 Max 上的效能。

設定 `LUNAMICA_HT35_DOWN_TG=64`、`128` 或 `256` 後，只有原生混合精度、M=1、D=2048、I=SI=512、E=256、K=8 才會使用專用核心。每個 SIMD 都負責一個輸出，按原順序累加八個已排序的專家和共享專家，最後做 SIMD 加總與選用的 HC 注入。解除變數並重新初始化就會回到原版。無效值、管線不可用和其他列數沿用原路徑。

## 測量

[合成輸入及檢查](ht35_down_tg.mm) 與 [逐輪計時](ht35_down_tg.csv) 同版。由 `e8dfac697bcfe94b729d42e6f5e505d5be7bf374` 加本次變更及整合所需的 `Moe` 內 `friend struct Ht35Route;` 編譯。實測檔案的 Git blob 可用 `git hash-object` 核對。

| 檔案 | Git blob |
|---|---|
| ht_moe_metal.hpp | `b88024f2ef036bfe93dacd3a7d4387b18ab40794` |
| qwen4_moe.mm | `15c9949d9b66ccde0ee86972c116cb84f99a91ed` |
| ht35_down_tg.mm | `a987232fac05948bf1f4bb1b7f005790cf3782df` |

每個程序都先檢查數值，再對每種組合暖機一批。每批在同一個 concurrent encoder 依序做 32 次 M=1 呼叫，呼叫之間加 buffer barrier。以 GPU 命令緩衝區的起迄時間差除以 32，單位為微秒，未計主機編碼和編譯。每個模式各用 5 個獨立程序，每個程序 20 輪，各輪起始專家組相同的四個設定依平衡拉丁方交錯。從每輪基準和候選算 `100 × (1 − 候選時間 / 原版時間)`，再取 100 輪中位數。正值代表較快。

| 工作 | 原版 μs 中位 | 64 μs 中位 | 128 μs 中位 | 256 μs 中位 | 64 配對改善及勝場 | 128 配對改善及勝場 | 256 配對改善及勝場 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 固定 down | 104.551 | 105.770 | 101.301 | 100.687 | −5.26% · 42 | +1.71% · 53 | −2.33% · 47 |
| 輪換 down | 102.730 | 107.525 | 107.485 | 106.165 | +0.49% · 50 | −2.87% · 45 | +0.76% · 50 |
| 輪換整層 MoE | 352.936 | 350.788 | 356.079 | 347.656 | +0.37% · 52 | +1.01% · 54 | +1.93% · 58 |

- CSV 中 `tg0` 指原版 128 執行緒，`tg128` 指新單列核心的 128 執行緒。四個輪序依次為 0/64/256/128、64/128/0/256、128/256/64/0、256/0/128/64。每四輪重複。
- `hot_down` 重複同一組專家。`rotating_down` 只更換專家索引，保留事先算好的中間值與路由權重，隔離權重存取的影響。`rotating_moe` 每次更換輸入，重新做路由、gate/up、down 與 HC 注入。輪換模式每批走遍 32 組互斥的 top-8。
- 逐位比對每個程序 126 組，含串行與並行、M=1、2、8、9、選用 HC、top-k、機率、中間值、輸出與越界保護。另檢查無效配置、管線遺失及重新初始化。計時批次每個程序另比對 180 組最後的輸出和累積的 HC。五次執行全通過。重跑同一組資料只計為重複，沒有增加獨立題目。

開啟 256 執行緒後另跑 `ht_moe --full` 的 CPU 參考比較，M=1 融合模式的相對 L2 誤差約 9.50 × 10⁻⁸。既有 `ht35_route` 的 15 組合成路由測試及 `scripts/check-lunamica.sh` 也通過。

## 重現

從整合後的工作樹執行。CSV 紀錄用同一個 trial、mode、round 將標準輸出的四列合成一列，保留所有計時值。

```sh
bash scripts/check-lunamica.sh build
clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -Isrc -Isrc/core -Isrc/models/qwen4 -Ishaders tests/ht35_down_tg.mm build/libmometal_runtime.a build/libmometal_host.a -flto=thin -mmacosx-version-min=15.0 -framework Metal -framework Foundation -o build/ht35_down_tg
export MOMETAL_NO_BINARCHIVE=1 MOMETAL_SHADER_OVERRIDE_DIR="$PWD/shaders"
for run in 1 2 3 4 5; do
    build/ht35_down_tg > "build/ht35_down_tg-$run.csv" || exit 1
done
```

從隨附 CSV 重算各組的微秒中位數、配對中位改善、勝場與總時間改善。

```python
import csv, statistics

with open("tests/ht35_down_tg.csv") as f:
    rows = list(csv.DictReader(f))
for mode in ("hot_down", "rotating_down", "rotating_moe"):
    data = [r for r in rows if r["mode"] == mode]
    assert len({(r["trial"], r["round"]) for r in data}) == len(data) == 100
    base = [float(r["tg0"]) for r in data]
    for tg in ("tg0", "tg64", "tg128", "tg256"):
        x = [float(r[tg]) for r in data]
        gain = [100 * (1 - v / b) for b, v in zip(base, x)]
        print(mode, tg, statistics.median(x), statistics.median(gain),
              sum(v > 0 for v in gain), 100 * (1 - sum(x) / sum(base)))
```
