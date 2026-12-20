"""Recreate one four-lane cache input on stdout. Does not contact a server."""
import argparse
import json
import sys
from inputs import base


def document_case(seed, lines, lane, turn, marked=True):
    if not (0 <= lane < 4 and 0 <= turn < 3 and lines in (100, 520, 530)):
        raise ValueError("unexpected document case")
    order = base.table(lines, seed)[2]
    doc, answers, _ = base.table(lines, seed + 731 * lane)
    request, target = base.lookup(doc, answers, order[turn])
    raw = request["messages"][0]["content"]
    if not raw.startswith(doc):
        raise ValueError("wrong document prefix")
    if marked:
        request["messages"][0]["content"] = [
            {"type": "text", "text": doc, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": raw[len(doc):]},
        ]
    return request, raw, target, len(doc.encode("utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=[9851, 11627, 20077], default=9851)
    ap.add_argument("--lines", type=int, choices=[100, 520, 530], default=530)
    ap.add_argument("--lane", type=int, choices=range(4), default=0)
    ap.add_argument("--turn", type=int, choices=range(3), default=0)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--format", choices=["request", "text", "answer", "offset"], default="request")
    args = ap.parse_args()
    body, text, want, size = document_case(args.seed, args.lines, args.lane, args.turn, not args.plain)
    if args.format == "text":
        sys.stdout.write(text)
    elif args.format == "offset":
        print(size)
    else:
        print(json.dumps(body if args.format == "request" else want,
                         ensure_ascii=False, separators=(",", ":")))
