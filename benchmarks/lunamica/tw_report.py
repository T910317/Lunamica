"""Recompute HT22 descriptive counts from redacted, per-attempt records."""
from collections import Counter
import json
from pathlib import Path
from statistics import median


def load():
    root = Path(__file__).resolve().parents[2] / "docs/research/ht22"
    return [json.loads((root / (stem + ".json")).read_text(encoding="utf-8"))
            for stem in ("overall", "unsealed", "unsealed2", "pairs")]


def ordered(items, n=30, key="id"):
    if [v[key] for v in items] != list(range(n)):
        raise ValueError("expected all IDs in order")
    return items


def score(items, first, second, pairs):
    arms = {}
    for name in ("base", "guide", "one", "revised", "review", "fresh"):
        rows = [v[name] for v in ordered(items)]
        passed = [v["issues"] == [] and v["finish"] == "stop" for v in rows]
        arms[name] = dict(**{"pass": sum(passed)}, new=sum(passed[22:]),
                          median_s=round(median(v["seconds"] for v in rows), 5),
                          issues=Counter(x for v in rows for x in v["issues"]))
    votes, flags = {}, {}
    for panel, group, choices in ((first, "pqm", ("base", "revised")), (second, "ab", ("first", "review"))):
        if set(panel) != set(group):
            raise ValueError("incomplete panel")
        for judge in group:
            rows = ordered(panel[judge], key="idx")
            prefs = Counter(v["pref"] for v in rows)
            allowed = {"T", "?"} if judge == "m" else {"-"} if panel is second else set()
            if set(prefs) - set(choices) - allowed:
                raise ValueError("unexpected ballot")
            votes[judge] = prefs
        for label in choices:
            flags[label] = sum(all(panel[j][i][label] == "1" for j in group[:2]) for i in range(30))
    result = dict(arms=arms, votes=votes, flags=flags)
    for i, pair in enumerate(ordered(pairs, n=13)):
        if pair["stream"] is not (i >= 10):
            raise ValueError("incorrect stream group")
    for label, group in (("plain", pairs[:10]), ("stream", pairs[10:])):
        out = dict(same=sum(row["same"] for row in group))
        for side in ("off", "on"):
            rows = [row[side] for row in group]
            out[side] = {k: sum(v[k] for v in rows) for k in ("wrong", "right", "board", "station")}
            out[side]["pass"] = sum(v["issues"] == [] for v in rows)
            out[side]["median_s"] = round(median(v["seconds"] for v in rows), 5)
        result[label] = out
    return result


if __name__ == "__main__":
    print(json.dumps(score(*load()), indent=2))
