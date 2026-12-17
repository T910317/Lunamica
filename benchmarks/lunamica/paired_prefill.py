"""Compare identical on/off client mixes, keeping priming in the measured duration."""
import json
from pathlib import Path
import sys

from short_completion import summarize


def compare(data):
    if set(data) != {"on", "off"} or len(data["on"]) != len(data["off"]):
        raise ValueError("unpaired conditions")
    for index, (a, b) in enumerate(zip(data["off"], data["on"])):
        if (a["index"] != index or b["index"] != index or bool(a["lead"]) != bool(b["lead"])
                or len(a["rows"]) != 7 or len(b["rows"]) != 7):
            raise ValueError("different order, warm-up or cohort size")
        for left, right in zip(a["rows"], b["rows"]):
            if (not left.get("body") or left["body"] != right.get("body") or
                    left["prompt"] != right["prompt"] or left["cached"] != right["cached"]):
                raise ValueError("request or cache state changed")
        if not a["lead"] and any(r["cached"] for r in a["rows"]):
            raise ValueError("unexpected prefix hit on a cold wave")
        if a["lead"]:
            seed = a.get("primer", {}).get("body")
            if not seed or seed != b.get("primer", {}).get("body"):
                raise ValueError("different priming request")
    report = {}
    for label, warm in (("cold", False), ("primed", True)):
        report[label] = {}
        for arm in ("off", "on"):
            trials = [w for w in data[arm] if bool(w["lead"]) == warm]
            summary = summarize(trials)
            summary["park_count"] = sum(len(w["park"]) for w in trials)
            summary["joined_count"] = sum(w["joined"] for w in trials)
            report[label][arm] = summary
    return report


if __name__ == "__main__":
    print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_text())), indent=2))
