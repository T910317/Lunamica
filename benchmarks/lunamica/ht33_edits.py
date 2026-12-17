"""Recompute HT33 edit latencies from the compact, de-identified record."""

import argparse
import json
import re
from pathlib import Path

from ht33_report import MLFIX, positive, require

DATA = Path(__file__).resolve().parents[2] / "docs/research/ht33"
# The one-token boundary and the complete-answer experiment are distinct.
PLAN = (
    ("ring", "edit", 81, 1250), ("ring", "history", 82, 1250), ("ring", "near", 11, 6390),
    ("bank", "history", 82, 1250), ("bank", "guest", 84, 1250),
    ("bank", "busy", 83, 550), ("bank", "churn", 85, 550), ("bank", "complete", 11, 6390),
    ("paging", "complete", 11, 6390),
    ("paging", "guest", 94, 1250), ("paging", "churn", 95, 550),
    ("paging", "fullbusy", 11, 6390),
)
BUILDS = {
    "ring": ("d4184c0ebd8627af3314d9bf7a1efa6742795125",
             "247ad721a8dc255d7a55d90610b8118701e0b24797226779cb83c0e4d90dcd69"),
    "bank": ("8e015b87f455c81a25cbe83a31d22928b6604f94",
             "e3ac32909a95fb84b5093bc55ee335fc69a19fa8051aaba3277323174aa94753"),
    "paging": ("c03f60d0c2e6d33a8d527e63ad30dcabb00e7f66",
               "10137f25af0eb2b74526f5ea133074838cba88addf7187d642d5099116f4fefb"),
}


def check_pair(pair):
    name = pair["scenario"]
    key = (pair["implementation"], name, pair["trial"], pair["rows"])
    require(key in PLAN, "unknown experiment")
    expected = 7 if name in ("churn", "fullbusy") else int(name in ("guest", "complete"))
    require(type(pair["short_between"]) is int and pair["short_between"] == expected, "guest count")
    a, b = pair["off"], pair["on"]
    for field in ("request_sha256", "result_sha256"):
        require(a[field] == b[field] and re.fullmatch("[a-f0-9]{64}", a[field]), field)
    require(pair["changed"] == [], "mismatched output")
    require(type(pair["checked_requests"]) is int and pair["checked_requests"] >= 5, "missing probes")
    require(a["n"] == b["n"] and a["tokens"] == b["tokens"], "length mismatch")
    require(a["hit"] == 0 and a["saved_at"] == [], "disabled arm has an edit checkpoint")
    for row in (a, b):
        for field in ("n", "hit", "tokens"):
            require(type(row[field]) is int, field)
        require(positive(row["first_s"]) and positive(row["original_s"]), "latency")
        require(0 <= row["hit"] < row["n"] and row["n"] + row["tokens"] <= 196608, "context")
        require(row["last_tool_ok"] is True, "no recovery")
        require(all(type(x) is int and 8192 <= x < row["n"] for x in row["saved_at"]), "checkpoint")
        if row["hit"]:
            require(row["hit"] in row["saved_at"], "hit without checkpoint")
        if name in ("edit", "guest"):
            require(type(row["early_hit"]) is int and row["early_hit"] == 0, "unsafe early reuse")
        if name == "near":
            require(row["n"] == 196607 and row["tokens"] == 1, "one-token probe")
        else:
            require(row["tokens"] == 20, "incomplete reply")
        if name in ("complete", "fullbusy"):
            require(row["n"] == 196544, "full reply length")
    require((("oneMore" if name == "near" else "edit") in pair["hit_deltas"]) ==
            (b["hit"] > 0), "inconsistent cache accounting")
    return {"version": key[0], "scenario": name, "trial": key[2],
            "prompt": b["n"], "generated": b["tokens"], "cached": b["hit"],
            "off_s": a["first_s"], "on_s": b["first_s"],
            "ttft_ratio": round(a["first_s"] / b["first_s"], 3)}


def summarize(doc):
    require(doc["builds"] == {k: list(v) for k, v in BUILDS.items()}, "wrong build")
    require(doc["adapter"] == MLFIX and type(doc["scale"]) is int and doc["scale"] == 1, "adapter")
    require(doc["kv_bits"] == 16 and doc["context"] == 196608, "configuration")
    observed = [(p["implementation"], p["scenario"], p["trial"], p["rows"]) for p in doc["pairs"]]
    require(observed == list(PLAN), "missing or reordered control")
    return [check_pair(row) for row in doc["pairs"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "edits.json")
    rows = summarize(json.loads(parser.parse_args().input.read_text(encoding="utf-8")))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
