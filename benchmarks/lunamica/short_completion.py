"""HT24 client timings. Counts cover seven replies per wave, excluding optional priming."""
import json
import math
import sys
from pathlib import Path
from statistics import median


def score(rows):
    """Rows use seconds relative to the host request. A tie is not early."""
    if not isinstance(rows, list) or len(rows) != 7:
        raise ValueError("expected a host and three two-request clients")
    for slot, row in enumerate(rows):
        if (not isinstance(row, dict) or type(row.get("slot")) is not int or row["slot"] != slot
                or type(row.get("correct")) is not bool
                or type(row.get("cached")) is not int or row["cached"] < 0
                or any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                       for k in ("start", "wall"))
                or row["start"] < 0 or row["wall"] <= 0):
            raise ValueError("invalid timing, slot or result")
    end = [round(r["start"] + r["wall"], 6) for r in rows]
    if (rows[0]["start"] != 0 or max(r["start"] for r in rows[:4]) >= min(end[:4])
            or any(rows[i+3]["start"] + 0.0001 < end[i] for i in (1, 2, 3))):
        raise ValueError("expected four overlapping clients and sequential follow-ups")
    early = [r for r, t in zip(rows[1:], end[1:]) if t < end[0]]
    return dict(correct=sum(r["correct"] for r in rows), early=len(early),
                early_correct=sum(r["correct"] for r in early),
                tool_hits=sum(r["cached"] > 0 for r in rows[4:]),
                longest_chain=round(max(end[i+3] - rows[i]["start"] for i in (1, 2, 3)), 6))


def summarize(waves):
    """Recompute timing from sanitized client receipts. Correctness is checked upstream."""
    if not waves:
        raise ValueError("missing waves")
    scores = []
    durations = []
    guest = []
    for w in waves:
        rows = w["rows"]
        scores.append(score(rows))
        lead = w["lead"]
        if type(lead) not in (int, float) or not math.isfinite(lead) or lead < 0:
            raise ValueError("invalid priming duration")
        durations.append(round(lead + max(r["start"] + r["wall"] for r in rows), 4))
        guest.extend(r["wall"] for r in rows[1:])
    return dict(waves=len(waves), requests=len(waves)*7,
                correct=sum(s["correct"] for s in scores),
                early=sum(s["early"] for s in scores),
                early_correct=sum(s["early_correct"] for s in scores),
                all_short_early_and_correct=sum(s["early_correct"] == 6 for s in scores),
                guest_median=round(median(guest), 4),
                guest_p95=sorted(guest)[math.ceil(len(guest)*0.95)-1], guest_max=max(guest),
                max_chain=max(s["longest_chain"] for s in scores), execution_seconds=durations)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps({k: summarize(v) for k, v in data.items()}, indent=2))
