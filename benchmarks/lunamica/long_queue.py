"""HT18 long-context mixed workload and offline response/trace checks."""
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from bursts import digest, guest, read


def attachment():
    """Identical synthetic attachment and revision for both arms."""
    body, _ = guest(8, 2, False)
    system = "請使用指定工具。以下是無關附件。" + " map" * 16384 + "。附件結束，請只根據使用者提供的館員更正查詢。"
    user = ("整理圖書館的三批備忘。只依館員通知的最後一次更正呼叫一次查詢。附表與查詢無關。\n"
            "第一批。館員：關鍵字「陶藝」，原本上限 3 本，含已借出。\n" + " paper" * 65000 +
            "\n第二批。館員更正：查詢關鍵字改為「園藝」，上限 9 本，舊關鍵字與筆數均作廢。\n" + " stamp" * 65000 +
            "\n第三批。館員確認：只看目前可借的，其餘依第二批更正內容。\n" + " book" * 49514 +
            "\n請呼叫館藏查詢工具。依最新通知填入關鍵字、筆數以及是否只看目前可借的書。")
    body["messages"] = [dict(role="system", content=system), dict(role="user", content=user)]
    return body


def workload():
    yield "main", attachment(), ["search_books", dict(keyword="園藝", limit=9, available_only=True)]
    for j in range(16):
        yield f"g{j:02d}", *guest(8, j, False)


def measure(arm, record):
    rows = record["rows"]
    tasks = list(workload())
    names = [name for name, _, _ in tasks]
    if arm not in ("qa", "qb") or set(rows) != set(names):
        raise ValueError("incomplete workload")
    if rows["main"]["start"] != 0 or rows["main"]["hit"] != 0:
        raise ValueError("not a cold attachment")
    duration = rows["main"]["wall"]
    elapsed = []
    early = correct = 0
    for name, prompt, answer in tasks:
        row = rows[name]
        if digest(prompt) != row["hash"]:
            raise ValueError("request changed")
        for k in ("start", "wall", "headers"):
            t = row[k]
            if type(t) not in (float, int) or not math.isfinite(t) or t < 0:
                raise ValueError("invalid clock")
        if (not 0 < row["headers"] <= row["wall"] or type(row["hit"]) is not int or row["hit"] < 0):
            raise ValueError("invalid response")
        correct += int(json.dumps(row["answer"], sort_keys=True) == json.dumps(answer, sort_keys=True))
        if name != "main":
            if not 0 < row["start"] < min(1, duration):
                raise ValueError("no overlap at start")
            if abs(row["start"] - rows["g00"]["start"] - .015 * int(name[1:])) >= .035:
                raise ValueError("changed arrival pacing")
            elapsed.append(row["wall"])
            early += int(row["start"] + row["wall"] < duration)
    if sorted(names, key=lambda k: rows[k]["start"]) != names:
        raise ValueError("changed submission order")
    pos = spent = used = extra = 0
    for turn in record["checkpoints"]:
        if any(type(turn[k]) is not int for k in ("pos", "resumed", "spent", "served", "waiting")):
            raise ValueError("invalid counter")
        if (turn["pos"] - pos < 2048 or turn["pos"] != turn["resumed"] or turn["pos"] > 196288 - 512
                or turn["spent"] <= spent or turn["waiting"] != 16 - used
                or not 1 <= turn["served"] <= min(7, turn["waiting"])):
            raise ValueError("invalid yield")
        pos, spent = turn["pos"], turn["spent"]
        benefit = min(8, max(0, 2 * (pos // 4096 - 1))) if arm == "qb" else 0
        ordinary = min(4, max(0, pos // 32768 - 1))
        count = turn["served"]
        if used + count > 8 + max(ordinary, benefit):
            raise ValueError("too many turns for work done")
        if len(turn["bonus"]) != max(0, used + count - max(used, 8 + ordinary)):
            raise ValueError("inconsistent extra grants")
        for i, (left, loan) in enumerate(turn["bonus"]):
            if (type(left) is not int or type(loan) is not int or not 1200000 <= loan <= 2000000
                    or left != 16 - (used + count - len(turn["bonus"]) + i)):
                raise ValueError("invalid bonus")
            extra += 1
        used += count
    if used != early or not used:
        raise ValueError("not an uninterrupted batch")
    return dict(ok=correct, early=early, bonus=extra, host_s=duration, pause_s=spent / 1e6,
                mean_s=mean(elapsed), median_s=median(elapsed), worst_s=max(elapsed),
                over30=sum(t > 30 for t in elapsed), over60=sum(t > 60 for t in elapsed))


if __name__ == "__main__":
    data = read(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if set(data) != {"qa", "qb"}:
        raise ValueError("need both arms")
    for arm in ("qa", "qb"):
        print(arm, *(f"{k}={round(v, 6)}" for k, v in measure(arm, data[arm]).items()))
