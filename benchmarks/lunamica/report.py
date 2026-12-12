"""Recompute the five-round comparison and reject incomplete or mismatched inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(folders, name):
    return [
        json.loads(s)
        for folder in folders
        for s in (folder / name).read_text().splitlines()
    ]


def exact(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            exact(value[k], v) for k, v in expected.items()
        )
    return value == expected


def score(folders):
    rows = read(folders, "task.jsonl") + read(folders, "eight.jsonl")
    rows += [dict(row, kind="ind") for row in read(folders, "ind.jsonl")]
    index = {
        (
            r["tag"],
            r["i"],
            "eight-" + r["kind"] if "rows" in r and r["kind"] != "ind" else r["kind"],
        ): r
        for r in rows
    }
    kinds = ["cold", "replay", "zh", "ind", "eight-cold", "eight-follow", "eight-edit"]
    check(len(index) == len(rows) == 105, "expect exactly 5 x 3 x 7 records")
    check(
        set(index) == {(t, i, k) for t in "ABC" for i in range(5) for k in kinds},
        "unexpected group or missing run",
    )
    hashes = {}
    summaries = {}
    for tag in "ABC":
        series = []
        for i in range(5):
            g = {k: index[tag, i, k] for k in kinds}
            correct = 0
            for k, r in g.items():
                inputs = r.get("rows", [r])
                n = {"ind": 4, "eight-cold": 8, "eight-follow": 8, "eight-edit": 9}.get(
                    k, 1
                )
                check(len(inputs) == n, "incomplete wave")
                if n > 1:
                    check(
                        sorted(x["j"] for x in inputs) == list(range(n)),
                        "duplicate request",
                    )
                for x in inputs:
                    j = x.get("j", 0)
                    key = (i, k, j)
                    check(
                        len(x["sha"]) == 64
                        and hashes.setdefault(key, x["sha"]) == x["sha"],
                        "prompt hash mismatch",
                    )
                    check(
                        x["visible"] is not None and 0 < x["visible"] <= x["elapsed"],
                        "invalid timing",
                    )
                    if k == "zh":
                        check(
                            x["finish"] == "length"
                            and x["usage"]["completion_tokens"] == 224,
                            "different output cap",
                        )
                        continue
                    if k.startswith("eight-"):
                        want = (
                            7639
                            if j == 8
                            else {
                                "batch": 4312 + 100 * i + int(k == "eight-edit"),
                                "ticket": 6321
                                + 71 * i
                                + 7 * j
                                + 3 * int(k == "eight-follow"),
                            }
                        )
                        try:
                            value = json.loads(x["answer"])
                        except ValueError:
                            value = None
                        correct += int(exact(value, want))
                    else:
                        want = 5681 + 18 * i + 3 * j if k == "ind" else 4157 + 13 * i
                        correct += int(x["answer"].strip() == str(want))
            cold = g["cold"]
            zh = g["zh"]
            check(
                cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
                "cold prompt was cached",
            )
            check(g["replay"]["sha"] == cold["sha"], "replay changed")
            series.append(
                dict(
                    round=i,
                    correct=correct,
                    ttft=cold["visible"],
                    prefill=round(cold["usage"]["prompt_tokens"] / cold["visible"], 2),
                    replay=g["replay"]["visible"],
                    zh=round(
                        (zh["usage"]["completion_tokens"] - 1)
                        / (zh["elapsed"] - zh["visible"]),
                        2,
                    ),
                    independent=g["ind"]["wall"],
                    shared=g["eight-cold"]["wall"],
                    follow=g["eight-follow"]["wall"],
                    edit=g["eight-edit"]["wall"],
                    short=next(
                        x["visible"] for x in g["eight-edit"]["rows"] if x["j"] == 8
                    ),
                    hits=sum(
                        x["usage"]["prompt_tokens_details"]["cached_tokens"] >= 8217
                        for x in g["eight-cold"]["rows"]
                    ),
                )
            )
        summaries[tag] = dict(
            correct=sum(x["correct"] for x in series),
            hits=sum(x["hits"] for x in series),
            median={
                k: median(x[k] for x in series)
                for k in series[0]
                if k not in ("correct", "round", "hits")
            },
            samples=series,
        )
    summaries["input_digest"] = hashlib.sha256(
        json.dumps(sorted(hashes.items())).encode()
    ).hexdigest()
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    print(json.dumps(score(parser.parse_args().folders), indent=2))
