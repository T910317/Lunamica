"""SSD prefix-cache cost curve. Model-free: reads measured rates, prints when restore beats prefill.

Input JSON (one per model, KV precision and machine), all measured on the target Mac:
  prefill_tok_s     full prefill throughput for the prefix
  kv_bytes_per_tok  checkpoint bytes per prefix token (header and model state included)
  write_mb_s        application write rate including serialization (MB = 1e6 bytes)
  read_mb_s         read rate including restore into the model, measured separately cold and warm
  write_fixed_us    per-save overhead (open, fsync, rename)
  read_fixed_us     per-restore overhead (open, checksum, mmap)
Estimate whole checkpoint bytes by rounding up. Truncate each total time to
whole microseconds after adding overhead. The curve covers only the timing
test in luna_disk_v1. Capacity, write budget and free space are separate gates.
"""

import argparse
from fractions import Fraction
import json
import math
import sys

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
REUSES = (1, 2, 3, 5, 10)
FIELDS = ("prefill_tok_s", "kv_bytes_per_tok", "write_mb_s", "read_mb_s")
U32_MAX = 2**32 - 1
U64_MAX = 2**64 - 1


def _integer(key, value, low=0, high=U64_MAX):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    return value


def _measurement(rates, key, *, optional=False):
    value = rates.get(key, 0)
    if (type(value) not in (int, float)
            or (isinstance(value, float) and not math.isfinite(value))
            or value < 0 or (not optional and value == 0)):
        sign = "nonnegative" if optional else "positive"
        raise ValueError(f"{key} must be a finite {sign} number")
    # Use decimal rate values directly. Binary floats can turn 7 / 0.07 into 99 us.
    return Fraction(str(value))


def costs(rates, tokens):
    if not isinstance(rates, dict):
        raise ValueError("rates must be a JSON object")
    _integer("tokens", tokens, low=1)
    prefill_rate, bytes_per_tok, write_rate, read_rate = (_measurement(rates, k) for k in FIELDS)
    size = _integer("bytes", math.ceil(tokens * bytes_per_tok), low=1)
    prefill = tokens * 1_000_000 / prefill_rate
    write = size / write_rate + _measurement(rates, "write_fixed_us", optional=True)
    read = size / read_rate + _measurement(rates, "read_fixed_us", optional=True)
    return {"tokens": tokens, "bytes": size, "prefill_us": _integer("prefill_us", int(prefill)),
            "write_us": _integer("write_us", int(write)), "read_us": _integer("read_us", int(read))}


def worth(c, reuse):
    _integer("reuse", reuse, high=U32_MAX)
    threshold = break_even(c)
    return threshold is not None and reuse >= threshold


def break_even(c):
    """First strictly profitable reuse count, or None if none fits the u32 ABI."""
    gain = _integer("prefill_us", c["prefill_us"]) - _integer("read_us", c["read_us"])
    write = _integer("write_us", c["write_us"])
    if gain <= 0:
        return None
    threshold = write // gain + 1
    return threshold if threshold <= U32_MAX else None


def curve(rates, lengths=LENGTHS, reuses=REUSES):
    reuses = tuple(reuses)
    rows = []
    for n in lengths:
        c = costs(rates, n)
        c["break_even_reuse"] = break_even(c)
        c["save"] = {str(r): worth(c, r) for r in reuses}
        rows.append(c)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rates", help="measured rates JSON")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args(argv)
    try:
        with open(args.rates, encoding="utf-8") as f:
            rows = curve(json.load(f))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if args.json:
        json.dump(rows, sys.stdout, indent=2)
        print()
        return
    print("tokens\tMB\tprefill_ms\twrite_ms\tread_ms\tbreak_even_reuse")
    for r in rows:
        be = r["break_even_reuse"] if r["break_even_reuse"] is not None else "never"
        print(f"{r['tokens']}\t{r['bytes'] / 1e6:.1f}\t{r['prefill_us'] / 1e3:.1f}\t"
              f"{r['write_us'] / 1e3:.1f}\t{r['read_us'] / 1e3:.1f}\t{be}")


if __name__ == "__main__":
    main()
