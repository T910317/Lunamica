"""Regenerate only the public, synthetic requests used in the HT35 trials."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "lunamica"))
import ht35_inputs as held
import ht35_fresh as fresh

spec = importlib.util.spec_from_file_location("alpha1_inputs", HERE.parent / "alpha1" / "inputs.py")
alpha1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alpha1)
digest = alpha1.digest


def requests(kind, seed):
    if kind in ("cold", "cap", "warm", "bursts", "quality", "toolset"):
        yield from alpha1.cases(kind, seed)
    elif kind in ("first", "smoke"):
        doc, codes, order = alpha1.table({"first": 300, "smoke": 530}[kind], seed)
        yield "cold", *alpha1.lookup(doc, codes, order[0])
    elif kind == "lanes":
        for i, row in enumerate(alpha1.cases("bursts", seed)):
            if i == 12:
                break
            yield row
    elif kind == "bigprose":
        head = alpha1.table(4270, seed)[0]
        task = alpha1.FIXTURES["generation"][0]
        yield "continuous", alpha1.request(head + "以上資料到此結束，請改做下面的任務。" + task, 256), None
    elif kind == "repeatdc":
        for rep in range(3):
            for i, task in enumerate(alpha1.FIXTURES["generation"]):
                yield f"prose{2*rep+i}", alpha1.request(f"第{rep+1}組。"+task, 192), None
    elif re.fullmatch("held[0-9]", kind):
        yield list(held.cases())[int(kind[4:])]
    elif re.fullmatch(r"fresh([0-9]|1[01])", kind):
        yield list(fresh.cases())[int(kind[5:])]
    else:
        raise ValueError("unknown synthetic workload")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind")
    ap.add_argument("seed", type=int)
    ap.add_argument("--body", action="store_true", help="emit each synthetic request as JSONL")
    args = ap.parse_args()
    for key, body, expected in requests(args.kind, args.seed):
        if args.body:
            print(json.dumps(body, ensure_ascii=False, separators=(",", ":")))
        else:
            print(key, digest(body), digest(expected))
