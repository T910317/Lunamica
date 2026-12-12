"""Reproduce the synthetic R24 or R27 requests against a dedicated loopback server."""

import argparse
import json
import os
import time
from pathlib import Path


def write(name, data):
    with open(name, "a", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def log(*message):
    print(time.strftime("%H:%M:%S"), *message, flush=True)


def main():
    import client
    import eight
    import finalbench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=["A", "B", "C", "D"])
    parser.add_argument("iteration", type=int, choices=range(5))
    parser.add_argument(
        "--suite", choices=["finalbench", "timing"], default="finalbench"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory for this run"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.out)
    finalbench.counts[args.tag] = eight.counts[args.tag] = args.iteration
    client.invoke("只輸出 OK。" + " record 0." * 340, "none", 16)
    test = finalbench if args.suite == "finalbench" else eight
    test.run(args.tag, ["warm"], args.suite)


if __name__ == "__main__":
    main()
