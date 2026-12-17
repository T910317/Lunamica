"""Recompute HT26 outcomes from anonymized paired ratings. No model or network."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys


# Case numbers are local to each suite. Each case has all four settings.
GROUPS = {"limits": range(12), "role": range(8), "work": range(8, 16),
          "zh": (0, 3, 6, 9), "en": (1, 5, 7, 11), "ja": (2, 4, 8, 10)}
ARMS = "abdg"
FIELDS = {"group", "case", "arm", "masks", "issues", "wall", "generated",
          "reasoning", "hit", "finish"}
ISSUES = {"incomplete", "empty", "length", "script", "literal", "required", "stale"}


def validate(rows):
    expected = {(g, i, a) for g, ids in GROUPS.items() for i in ids for a in ARMS}
    for r in rows:
        if not isinstance(r, dict) or set(r) != FIELDS:
            raise ValueError("unknown record shape")
        key = r["group"], r["case"], r["arm"]
        if (not isinstance(key[0], str) or type(key[1]) is not int or
                not isinstance(key[2], str) or key not in expected):
            raise ValueError("unexpected or repeated trial")
        expected.remove(key)
        votes = r["masks"]
        if (not isinstance(votes, list) or len(votes) != 2 or
                any(type(v) is not int or not 0 <= v <= 15 for v in votes)):
            raise ValueError("need two valid reviewer masks")
        flags = r["issues"]
        if (not isinstance(flags, list) or any(not isinstance(v, str) or v not in ISSUES for v in flags)
                or len(set(flags)) != len(flags)):
            raise ValueError("invalid mechanical findings")
        if (type(r["wall"]) not in (float, int) or not math.isfinite(r["wall"]) or r["wall"] <= 0 or
                any(type(r[k]) is not int or r[k] < 0 for k in ("generated", "hit")) or
                type(r["reasoning"]) is not bool or r["finish"] not in ("stop", "length", "error")):
            raise ValueError("invalid measurement")
    if expected:
        raise ValueError("incomplete paired set")


def delivered(row):
    return (row["finish"] == "stop" and row["generated"] > 0 and
            not {"empty", "incomplete"}.intersection(row["issues"]))


def passes(row):
    return delivered(row) and not row["issues"] and not any(row["masks"])


def _arm(records, reference):
    ordered = sorted(r["wall"] for r in records)
    masks = [r["masks"][0] | r["masks"][1] for r in records]
    pairs = [(passes(reference[r["group"], r["case"]]), passes(r)) for r in records]
    return dict(n=len(records), passed=sum(after for _, after in pairs),
                gains_vs_a=pairs.count((False, True)), losses_vs_a=pairs.count((True, False)),
                mechanical_pass=sum(delivered(r) and not r["issues"] for r in records),
                issues=Counter(x for r in records for x in r["issues"]),
                reviewer_pass=sum(delivered(r) and not any(r["masks"]) for r in records),
                split_verdict=sum(bool(a) != bool(b) for a, b in (r["masks"] for r in records)),
                fact_flag=sum(bool(m & 3) for m in masks),
                added_or_wrong=sum(bool(m & 1) for m in masks),
                omitted=sum(bool(m & 2) for m in masks),
                language=sum(bool(m & 4) for m in masks), form=sum(bool(m & 8) for m in masks),
                unfinished=sum(not delivered(r) for r in records),
                with_reasoning=sum(r["reasoning"] for r in records),
                with_hit=sum(r["hit"] > 0 for r in records),
                median_generated=median(r["generated"] for r in records),
                median_s=round(median(ordered), 5), p95_s=ordered[math.ceil(len(ordered)*0.95)-1])


def score(rows):
    validate(rows)
    suites = {k: (k,) for k in GROUPS}
    suites.update(natural=("role", "work"), languages=("zh", "en", "ja"))
    result = {}
    for name, groups in suites.items():
        subset = [r for r in rows if r["group"] in groups]
        ref = {(r["group"], r["case"]): r for r in subset if r["arm"] == "a"}
        result[name] = {a: _arm([r for r in subset if r["arm"] == a], ref) for a in ARMS}
    return result


if __name__ == "__main__":
    print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))),
                     indent=2, sort_keys=True))
