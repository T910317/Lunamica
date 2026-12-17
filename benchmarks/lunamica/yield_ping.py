"""HT17 offline summary. Rebuild expected values independently of the modified request."""
import math
from pathlib import Path
from statistics import median
import sys

from bursts import host, read


def measure(runs):
    if set(runs) != {"a1", "a2", "b1", "b2"} or any(set(v) != {"z2", "z3", "z4"} for v in runs.values()):
        raise ValueError("incomplete paired runs")
    groups = {}
    for key, cases in runs.items():
        for trial, v in cases.items():
            for field in ("guests", "tools", "n", "stop", "checkpoint", "hit"):
                if type(v[field]) is not int:
                    raise ValueError("non-integer counter")
            for field in ("closed", "longest", "recover", "retry", "next_delay"):
                t = v[field]
                if type(t) not in (float, int) or not math.isfinite(t) or t <= 0:
                    raise ValueError("invalid time")
            if (v["guests"], v["tools"], v["checkpoint"]) != (8, 6, 4096):
                raise ValueError("different workload")
            if not (v["checkpoint"] <= v["stop"] < v["n"] and 0 <= v["hit"] <= v["stop"]):
                raise ValueError("invalid positions")
            _, original = host(157 + int(trial[1]))
            first, _, last = original.split(",")
            expected = ",".join((first, "790122", last))
            group = groups.setdefault((key[0], trial != "z3"), [])
            group.append((v, v["replay"] == expected))
    result = {}
    for k, pairs in groups.items():
        result[k] = dict(cases=len(pairs), guests=sum(v["guests"] for v, _ in pairs),
                         tools=sum(v["tools"] for v, _ in pairs), fresh_answers=sum(ok for _, ok in pairs),
                         extra=median(v["stop"] - v["checkpoint"] for v, _ in pairs),
                         recover_s=median(v["recover"] for v, _ in pairs),
                         end_to_end_s=median(v["next_delay"] + v["recover"] for v, _ in pairs),
                         retry_s=median(v["retry"] for v, _ in pairs))
    return result


if __name__ == "__main__":
    for (arm, stream), metrics in sorted(measure(read(Path(sys.argv[1]).read_text(encoding="utf-8"))).items()):
        print(arm, "stream" if stream else "ordinary",
              *(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
