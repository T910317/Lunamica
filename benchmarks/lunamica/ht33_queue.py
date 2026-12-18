"""Recheck the instrumented HT33 scheduler series without starting a model."""

from collections import Counter
from statistics import median
from ht33_study import load
from ht33_report import MLFIX, positive, require


def unique(rows, *keys):
    for key in keys:
        require(len({r[key] for r in rows}) == 1, key)


def verify_order(data, overlap):
    require(data["adapter"] == MLFIX and data["kv_bits"] == 16 and data["context"] == 196608, "settings")
    groups = data["groups"]
    require([(g["build"], g["seed"]) for g in groups] ==
            [("spare", 29), ("spare", 32), ("tail", 29), ("tail", 32)], "order of cohorts")
    for group in groups:
        arms = group["arms"]
        options = ["control", "spare"] if group["build"] == "spare" else ["control", "tail", "both"]
        require([r["option"] for r in arms] == options, "options")
        unique(arms, "body", "result")
        for r in arms:
            require(r["correct"] == 44 and len(r["failed"]) == 8 and r["requests"] == 54, "mixed checks")
            require(r["failed"] == arms[0]["failed"], "lost failure")
            waves = r["waves"]
            require([t["count"] for t in waves] == [4, 8, 16], "width")
            require(all(t["host_cached"] == 0 and t["succeeded"] == t["count"] + 1 for t in waves), "wave")
            events = r["events"]
            require([t["number"] for t in events] == list(range(1, 17)), "order")
            require([t["serial"] for t in events] == list(range(14, 30)), "ticket")
            require(all(t["tool"] == (t["number"] % 2 == 0) and
                        0 <= t["wait_us"] / 1e6 < t["time_s"] for t in events), "wait")
            require(len({t["request"] for t in events}) == 16, "duplicate response")
            require(max(t["time_s"] for t in events) == waves[-1]["guest_max"], "max")
            order = [t["number"] for t in sorted(events[1::2], key=lambda z: z["request"])]
            require(order == r["tool_order"], "delivery order")
            require(sum(a > b for i, a in enumerate(order) for b in order[i + 1:]) == r["inversions"], "inversions")

    require(len(overlap) == 3, "overlap")
    unique(overlap, "input_hash", "result_hash")
    for probe in overlap:
        require(probe["requests"] == 40 and probe["score"] == 38, "live returns")
        a = probe["abort"]
        require(a["ticket"]["req"] == 0 and a["ticket"]["limit"] == 287 and
                0 < a["cancel_after_open"] < a["ticket"]["wait_us"] / 1e6 and a["salvaged"] == 263, "abort")
        require(len(probe["cohorts"]) == 2, "cohorts")
        for wave, n in zip(probe["cohorts"], [20, 16]):
            require(len(wave["rows"]) == wave["success"] == n, "overlap size")
            require(wave["wall_s"] == round(max(t[0] + t[2] for t in wave["rows"].values()), 4), "wall")
        rows = probe["cohorts"][0]["rows"]
        require(0 < rows["long343"][0] < rows["long342"][2] and
                rows["long343"][0] < rows["g344T00"][0] < rows["long342"][2], "arrival")
    return [[r["inversions"] for r in g["arms"]] for g in groups]


def verify_loans(data):
    require(data["adapter"] == MLFIX and data["kv_bits"] == 16 and data["context"] == 196608, "settings")
    runs = data["runs"]
    mixed = ["ctk", "cta", "ctc", "lnx", "lny", "pax", "pay", "pby", "pbx"]
    require(set(runs) == set(mixed + ["egx", "egy", "abortlow"]), "coverage")
    unique([runs[tag] for tag in mixed], "mix_inputs", "mix_outputs")
    unique([runs[tag] for tag in mixed[:5]], "inputs", "outputs")
    unique([runs["egx"], runs["egy"]], "inputs", "outputs")
    for tag in mixed:
        r = runs[tag]
        require(r["low"] is tag.endswith("y"), "wrong arm")
        require(r["passed"] == r["cases"] == (26 if tag in mixed[:5] else 9) and not r["failed"], "score")
        require(all(r["jobs"][k]["reasoning"] for k in ["R01", "R03", "C02", "C04"]), "reasoning mode")
        require(all(positive(t["wall"]) for t in r["jobs"].values()), "latency")
        if tag in mixed[:5]:
            require(r["close"]["retired"] == 1 and positive(r["close"]["half_s"]), "client close")
        if tag != "ctk":
            require(len(r["events"]) == 4 and all(bool(t["resumable"]) == r["low"] for t in r["events"]), "gate")

    for tag in ("egx", "egy"):
        r = runs[tag]
        require(r["passed"] == 15 and r["cases"] == 16 and r["failed"] == ["lateB"], "penalty")
        require(len(r["events"]) == 12 and r["low"] is tag.endswith("y"), "edge size")
        require(Counter(t["limit"] for t in r["events"]) == Counter([512] * 8 + [111, 112, 113, 513]), "caps")
        for t in r["events"]:
            require(bool(t["resumable"]) == (tag == "egy" and t["limit"] <= 512), "cap guard")
        for limit in (111, 112, 113):
            case = r["jobs"][f"cap{limit}"]
            require(case["out"] == limit and case["finish"] == "length", "transport")
    for tag in ("lny", "pay", "pby", "egy"):
        r = runs[tag]
        require(r["park"] and Counter((t[0], t[1]) for t in r["park"]) ==
                Counter((t[0], t[1]) for t in r["restored"]), "resume accounting")
        for n, pos, restored, source in r["restored"]:
            require(0 < n <= 112 and ((source == "ram" and pos == restored) or
                                      (source == "none" and not restored)), "resume source")
    require({r[3] for r in runs["egy"]["restored"]} == {"ram", "none"}, "both restore paths")
    aborted = runs["abortlow"]
    require(aborted["passed"] == aborted["cases"] == 6 and len(aborted["park"]) == 1 and
            aborted["disconnect"]["parked"] and not aborted["disconnect"]["resumed"]
            and not aborted["restored"], "cancel at pause")

    def times(keys):
        def stat(task):
            return round(median(runs[k]["jobs"][task]["wall"] for k in keys), 5)
        return {name: stat(name) for name in ("long406", "C04", "g406T01", "g406T03", "C02", "R01", "R03")}
    return times(("pax", "pbx")), times(("pay", "pby"))


if __name__ == "__main__":
    print(verify_order(load("queues"), load("overlap")))
    print(verify_loans(load("loans")))
