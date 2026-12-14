"""Check all HT20 attempts, including parked and late replies."""
from pathlib import Path
import sys

from bursts import read
from timed_text import measure as check


ARMS = ("a0", "b0", "b00", "a00", "final")


def measure(label, record):
    if label not in ARMS:
        raise ValueError("unknown run")
    stats = check("b9" if label == "final" else "b0", record, early_credit=not label.startswith("a"))
    stats["borrowed"] = sum(i[1] > 8 for t in record["checkpoints"] for i in t["invites"])
    stats["over45"] = sum(k != "main" and v["wall"] > 45 for k, v in record["rows"].items())
    return stats


if __name__ == "__main__":
    data = read(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if set(data) != set(ARMS):
        raise ValueError("need four all-tool runs and one mixed run")
    for key in ARMS:
        print(key, *(f"{k}={round(v, 6)}" for k, v in measure(key, data[key]).items()))
