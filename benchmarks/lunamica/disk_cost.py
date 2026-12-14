"""SSD prefix-cache cost curve. Model-free: reads measured rates, prints when restore beats prefill.

Input JSON (one per model, KV precision and machine), all measured on the target Mac:
  prefill_tok_s     full prefill throughput for the prefix
  kv_bytes_per_tok  checkpoint bytes per prefix token (header and model state included)
  write_mb_s        application write rate including serialization (MB = 1e6 bytes)
  read_mb_s         read rate including restore into the model; cold and warm measured separately
  write_fixed_us    per-save overhead (open, fsync, rename)
  read_fixed_us     per-restore overhead (open, checksum, mmap)
The decision mirrors luna_disk_v1: save only if reuse * (prefill - read) > write.
"""

import argparse
import json
import sys

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
REUSES = (1, 2, 3, 5, 10)
FIELDS = ("prefill_tok_s", "kv_bytes_per_tok", "write_mb_s", "read_mb_s")


def costs(rates, tokens):
    for key in FIELDS:
        if not rates.get(key, 0) > 0:
            raise ValueError(f"{key} must be positive")
    size = tokens * rates["kv_bytes_per_tok"]
    prefill = int(tokens * 1e6 / rates["prefill_tok_s"])
    write = int(size / rates["write_mb_s"]) + int(rates.get("write_fixed_us", 0))
    read = int(size / rates["read_mb_s"]) + int(rates.get("read_fixed_us", 0))
    return {"tokens": tokens, "bytes": int(size), "prefill_us": prefill, "write_us": write, "read_us": read}


def worth(c, reuse):
    return reuse * max(c["prefill_us"] - c["read_us"], 0) > c["write_us"]


def break_even(c):
    """Smallest reuse count that pays for the write, or None if restore is never faster."""
    gain = c["prefill_us"] - c["read_us"]
    if gain <= 0:
        return None
    return c["write_us"] // gain + 1


def curve(rates, lengths=LENGTHS, reuses=REUSES):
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
    with open(args.rates, encoding="utf-8") as f:
        rows = curve(json.load(f))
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
