"""Validate and recompute paired HT33 results. This script does not run a model."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

MLFIX = "44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7"
FLAGS = ("FAST_DECODE", "FAST_GDN", "FAST_HC", "FAST_HEAD", "FAST_MOE", "Q8_REG")
CANDIDATE = tuple(sorted(FLAGS + ("FAST_HC_VEC", "EDIT_PREFIX")))
PROFILES = {"paired": FLAGS, "candidate": CANDIDATE, "current": CANDIDATE}
TOOLS = {f"tool{i}{mode}" for i in range(6) for mode in ("required", "auto")}
QUESTIONS = (
    TOOLS
    | {f"{n}{variant}" for n in (310, 1250) for variant in ("cold", "again", "branch")}
    | {f"zh{i}" for i in range(6)}
    | {f"code{i}" for i in range(4)}
)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate(row, flags=FLAGS):
    for name in ("short_first", "first", "again_first", "branch_first"):
        require(positive(row[name]), name)
    for name in ("request", "result", "commit", "binary", "profile", "adapter", "model"):
        size = 40 if name == "commit" else 64
        require(isinstance(row[name], str) and re.fullmatch("[0-9a-f]{%d}" % size, row[name]), name)
    for name in ("hit", "short_hit", "again_hit", "branch_hit", "n", "short_n", "trial",
                 "kv", "context", "tools", "tool_pass", "cases"):
        require(type(row[name]) is int, name)
    require(row["arm"] in ("A", "B") and row["trial"] > 0, "arm/trial")
    require(row["flags"] == (list(flags) if row["arm"] == "B" else []), "acceleration flags")
    require(row["adapter"] == MLFIX and positive(row["scale"]) and row["scale"] == 1,
            "wrong or missing output correction")
    require(row["kv"] == 16 and row["context"] == 196608, "profile")
    require(0 < row["short_n"] < row["n"] < row["context"], "length")
    require(row["hit"] == row["short_hit"] == 0, "not cold")
    require(row["again_hit"] == row["n"] - 1 and 0 < row["branch_hit"] < row["n"], "reuse")
    # Each decode probe must complete the same token budget before its speed is meaningful.
    require(row["decode_tokens"] == [192, 192] and
            all(type(t) is int for t in row["decode_tokens"]), "decode length")
    for name in ("decode", "server_decode"):
        require(isinstance(row[name], list) and len(row[name]) == 2 and
                all(positive(x) for x in row[name]), name)
    require(row["cases"] == len(QUESTIONS) + 2 and row["tools"] == len(TOOLS) and
            0 <= row["tool_pass"] <= len(TOOLS), "coverage")
    failed = row["failed"]
    require(isinstance(failed, list) and all(isinstance(s, str) and s in QUESTIONS for s in failed)
            and len(failed) == len(set(failed)), "failed case IDs")
    require(len(TOOLS.difference(failed)) == row["tool_pass"], "tool score")


def aggregate(rows):
    def middle(key, unit=1):
        return round(median(r[key] * unit for r in rows), 4)

    # Reaching the output cap is a streaming check, not a correct answer.
    total = len(QUESTIONS) * len(rows)
    wrong = sum(len(r["failed"]) for r in rows)
    return {
        "short_ttft_s": middle("short_first"),
        "ttft_s": middle("first"),
        "read_tok_s": round(median(r["n"] / r["first"] for r in rows), 3),
        "repeat_ttft_ms": middle("again_first", 1000),
        "branch_ttft_ms": middle("branch_first", 1000),
        "decode_tok_s": round(median(x for r in rows for x in r["decode"]), 3),
        "server_decode_tok_s": round(median(x for r in rows for x in r["server_decode"]), 3),
        "score": [total - wrong, total],
        "tools": [sum(r["tool_pass"] for r in rows), sum(r["tools"] for r in rows)],
    }


def compare(rows, flags=FLAGS):
    require(flags in PROFILES.values(), "unknown profile")
    groups = {}
    for row in rows:
        validate(row, flags)
        group = groups.setdefault(row["trial"], {})
        require(row["arm"] not in group, "duplicate arm")
        group[row["arm"]] = row
        for field in ("model", "kv", "context", "commit", "binary", "profile", "adapter", "scale"):
            require(row[field] == rows[0][field], f"changed {field}")
    require(groups, "no samples")
    changed, new_failures, relative = [], {}, []
    for k, group in sorted(groups.items()):
        require(group.keys() == {"A", "B"}, "unpaired trial")
        a, b = group["A"], group["B"]
        for field in ("request", "short_n", "n"):
            require(a[field] == b[field], f"unpaired {field}")
        if a["result"] != b["result"] or set(a["failed"]) != set(b["failed"]):
            changed.append(k)
        worse = sorted(set(b["failed"]) - set(a["failed"]))
        if worse:
            new_failures[str(k)] = worse
        relative.append({
            "read_speed_pct": 100 * (a["first"] / b["first"] - 1),
            "ttft_saved_pct": 100 * (1 - b["first"] / a["first"]),
            "decode_speed_pct": 100 * (median(b["decode"]) / median(a["decode"]) - 1),
        })
    return {
        "pairs": len(groups), "changed_pairs": changed, "new_failures": new_failures,
        "shared_failures": sorted(set.intersection(*(set(r["failed"]) for r in rows))),
        "relative": {key: round(median(q[key] for q in relative), 3) for key in relative[0]},
        "A": aggregate([g["A"] for g in groups.values()]),
        "B": aggregate([g["B"] for g in groups.values()]),
    }


def read_summary(profile="paired"):
    require(profile in PROFILES, "unknown profile")
    path = Path(__file__).resolve().parents[2] / "docs/research/ht33" / f"{profile}.json"
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="paired")
    args = parser.parse_args()
    doc = read_summary(args.profile)
    result = compare(doc["runs"], PROFILES[args.profile])
    require(result == doc["summary"], "stored summary differs")
    print(json.dumps(result, indent=2, sort_keys=True))
