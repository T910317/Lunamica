# HT35 暫存器版 MoE 的單層對照

2026-12-20，Apple M4 Mini。基底 `13d6d6c45a1eba9fe555428c330f6fb07276c50d`，兩端都開啟 TAIL。暫存器版逐位一致，完整替換的 256 對全部變慢。只換 gate/up 或只換 down，四種分布的配對中位數也都變慢。保留原有引擎，這份原型僅由獨立測試載入。

## 方法

[程式](ht35_register.py) 沿用 [TAIL 的完整單層合成測試](ht35_tail.mm)，涵蓋 router、top-k、排序、Q6 路由投影、Q8 共享專家和加權合併。基準與候選都使用 `LUNAMICA_MIXED_TILE=1`、`LUNAMICA_FAST_MOE=1`、`LUNAMICA_HT35_TAIL=1`。測試另編譯 [兩種矩陣片段讀法](ht35_register.metal)，僅在候選替換 BM32 和 BM64 的指定管線。兩種讀法也直接處理同一管線內的共享 Q8，避免保留每工作群組的暫存空間。未單獨拆算共享 Q8 的影響。

- `word` 由每個 lane 讀取 16 個相鄰 Q6 碼，正好 3 個 32 位元字。每 16 個 K 位置從兩個來源各交換 3 個字，解出相隔 8 的兩組矩陣元素。
- `quartet` 每次用 4 個 Q6 碼的 24 位元。每 16 個 K 位置共交換 4 個字。最後一組往前讀 1 byte 後移位，避免越過列尾。Q8 每 4 個碼恰為一個字。
- 兩者保留 BF16 scale 與 bias、FP32 FMA 和矩陣乘加順序，以及兩次 FP16 寫回。測試檢查替換後的管線不需要靜態 threadgroup 記憶體。CPU 另驗證每組 8×64 中的全部碼與位移範圍。

每個程序先在 255、256、1535、1536、2048 列邊界和四個計時分布上，分別使用序列與並行編碼。逐位檢查專家 ID、權重、共享閘門、排序、SwiGLU 中間值、原始槽位和合併輸出，並檢查有限值及尾端。正式計時交錯 AB、BA，以每次完整 MoE 的 Metal 命令緩衝區結束減開始時間計算，排除載入、編譯和主機編碼，每對重驗最終輸出。未使用真實權重、語言模型、Core ML 或服務。

## 結果

[逐對資料](ht35_register.csv) 共 384 對，使用同一個測試執行檔。完整替換每種各兩個程序，單獨替換各一個程序。先期的 8 對短測和四碼版加入前的 128 對探測未列入下表。各程序的基準時間有漂移，僅在同一對內計算改善率 `100 × (1 − B/A)` 後取中位。正數較快。

| 佈局與替換範圍 | skew 2048 | spread 2048 | uniform 2048 | short 512 | 較快對數 |
|---|---:|---:|---:|---:|---:|
| word 全部 | −25.46% | −24.42% | −44.72% | −35.68% | 0/128 |
| quartet 全部 | −20.02% | −17.27% | −48.47% | −14.82% | 0/128 |
| quartet gate/up | −18.72% | −19.63% | −71.53% | −3.88% | 2/64 |
| quartet down | −1.84% | −1.41% | −0.09% | −3.59% | 25/64 |

`skew` 和 `spread` 各有 79 個專家取得 1–8 列，其餘採兩種不同分布。`uniform` 每個專家恰取 64 列，`short` 只有 BM32。資料顯示這兩種交換方式在這台 Mini 上沒有穩定收益。未取得暫存器使用、佔用率或指令計數，無法確認變慢原因。結果不涵蓋 Max 或整體推理速度。

## 重現

在同一版專案根目錄和獨立的 GPU 空檔執行，需 Apple Silicon、macOS、clang++、Metal、Python 3。建置腳本取用該版既有的測試與核心字串，在暫存目錄產生測試專用 Objective-C++。此次產生的 `register.mm` 的 SHA-256 為 `15025d1be804c2309d9e2abee813e030df689e4704e3367e6843cd282964c6ca`。

```bash
work="$(mktemp -d)"
probe=tests/ht35_register.py
python3 -B "$probe" "$work" --build-only
shasum -a 256 "$work/register.mm"
python3 -B "$probe" "$work" --run-only --layout quartet --repeat 2 > "$work/quartet.csv"
python3 -B "$probe" "$work" --run-only --layout word --repeat 2 > "$work/word.csv"
python3 -B "$probe" "$work" --run-only --layout quartet --mode gate > "$work/gate.csv"
python3 -B "$probe" "$work" --run-only --layout quartet --mode down > "$work/down.csv"
```

只重算已提交資料時，以下指令不執行 GPU 工作。每行依序為分布、對數、基準中位毫秒、候選中位毫秒、配對改善率中位、較快對數及合計時間改善率。

```bash
python3 -B - <<'PY'
import csv, sys
sys.path.insert(0, "tests")
from ht35_register import audit, summarize
audit()
with open("tests/ht35_register.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 384
for layout, mode in [("word","all"), ("quartet","all"), ("quartet","gate"), ("quartet","down")]:
    print(layout, mode, file=sys.stderr)
    summarize([r for r in rows if (r["layout"],r["mode"]) == (layout,mode)])
PY
```
