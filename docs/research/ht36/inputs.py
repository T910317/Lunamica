"""Regenerate one of the local synthetic requests without sending it."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks" / "lunamica"))
import ht35_fresh

spec = importlib.util.spec_from_file_location("alpha1_inputs", HERE.parent / "alpha1" / "inputs.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.MODEL = "ht36"


def cases(seed):
    yield "ping", base.request("只回覆這六個數字，不加標點。518203"), "518203"
    for label, body, target in base.cases("warm", seed):
        yield "follow" if label == "next" else label, body, target
    for i, text in enumerate(base.FIXTURES["generation"]):
        yield f"decode{i}", base.request(text, 192), None
    for label, body, target in ht35_fresh.cases():
        body["model"] = base.MODEL
        yield label, body, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[label for label, _, _ in cases(9851)])
    parser.add_argument("--seed", type=int, choices=range(9851, 9857), default=9851)
    parser.add_argument("--format", choices=["request", "text", "answer"], default="request")
    args = parser.parse_args()
    _, body, answer = next(x for x in cases(args.seed) if x[0] == args.case)
    if args.format == "text":
        if "tools" in body:
            parser.error("use the complete request for tool cases")
        sys.stdout.write(body["messages"][0]["content"])
    else:
        print(json.dumps(body if args.format == "request" else answer,
                         ensure_ascii=False, separators=(",", ":")))
