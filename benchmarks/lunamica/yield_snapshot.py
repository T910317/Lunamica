"""Replay the six-slot trace and check both HT21 switch comparisons."""
from pathlib import Path
import sys

from bursts import read
from timed_text import measure as check


RUNS = {"snapshots": ("a0", "b0", "b00", "a00", "final"),
        "last": ("a000", "b000", "live")}


def slots(record, enabled):
    history = {}
    resumes = []
    active = dropped = previous = None
    evicted = retired = reused = last_id = 0
    for event in record["events"]:
        op, *fields = event
        if any(type(i) is not int for i in fields):
            raise ValueError("non-integer slot event")
        if dropped is not None and op != "resume":
            raise ValueError("expected completion")
        if op == "save":
            slot, old, priority, pos, new = fields
            if not 0 <= slot < 6 or new not in (1, 2) or pos <= 0:
                raise ValueError("bad save")
            if (active and active[0] == slot) or history.get(slot, (old, priority)) != (old, priority):
                raise ValueError("unexpected replacement")
            evicted += int(old in (168, 176, 225) and priority == 2)
            reused += int(priority == 0)
            history[slot] = (pos, new)
        elif op == "tag" and enabled:
            pos, serial = fields
            if (active or serial <= last_id or not previous or previous[0] != "save"
                    or previous[-2:] != [pos, 2]):
                raise ValueError("unexpected checkpoint tag")
            active = (previous[1], pos, serial)
            last_id = serial
        elif op == "drop" and enabled:
            if not active or fields != [active[2], 1]:
                raise ValueError("wrong owner or failed retirement")
            slot, dropped, _ = active
            history[slot] = (dropped, 0)
            active = None
            retired += 1
        elif op == "resume":
            pos, = fields
            if enabled and pos != dropped:
                raise ValueError("unmatched resume")
            resumes.append(pos)
            dropped = None
        else:
            raise ValueError("unexpected event or disabled feature")
        previous = event
    if active or dropped is not None or resumes != [q["resumed"] for q in record["checkpoints"]]:
        raise ValueError("incomplete handoff")
    return dict(retired=retired, reused=reused, evictions=evicted)


def measure(label, record):
    if label not in RUNS["snapshots"] + RUNS["last"]:
        raise ValueError("unknown run")
    flag = label in ("b000", "live")
    mixed = label in ("final", "live")
    stats = check("b9" if mixed else "b0", record, early_credit=True, last_loan=flag)
    stats.update(slots(record, label not in ("a0", "a00")))
    stats["hits_n"] = sum(v["hit"] > 0 for v in record["rows"].values())
    stats["short_loans"] = sum(i[2] < 1200000 for q in record["checkpoints"] for i in q["invites"])
    return stats


def audit(name, data):
    if name not in RUNS or set(data) != set(RUNS[name]):
        raise ValueError("missing or extra runs")
    return {label: measure(label, data[label]) for label in RUNS[name]}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path = Path(arg)
        for label, row in audit(path.stem, read(path.read_text(encoding="utf-8"))).items():
            print(label, *(f"{k}={round(v, 6)}" for k, v in row.items()))
