"""One fresh native process per timed arm. Emit only validated aggregate JSON."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


def check(ok):
    if not ok:
        raise ValueError("invalid fixed replay")


def canonical(raw, fmt):
    if fmt == "csv":
        text = raw.decode("ascii").strip()
        check("\n" not in text and "\r" not in text)
        fields = [x.strip() for x in text.split(",")]
        check(len(fields) <= 50000 and all(re.fullmatch(r"[0-9]{1,10}", s) for s in fields))
        values = list(map(int, fields))
        check(max(values) <= 2147483647)
        raw = struct.pack("<%di" % len(values), *values)
    check(0 < len(raw) <= 200000 and not len(raw) % 4)
    check(all(i >= 0 for (i,) in struct.iter_unpack("<i", raw)))
    return raw


def validate(raw, prefix, segment, limit):
    check(0 < prefix < len(raw) // 4 <= limit <= 1048576 and 0 < segment <= 50000)
    return hashlib.sha256(raw).hexdigest()


def summary(samples, start):
    check(samples and all(math.isfinite(wall) and wall > 0 and math.isfinite(native)
                          and native >= 0 for wall, native in samples))
    wall = math.fsum(t[0] for t in samples)
    return dict(first=start, last=start+len(samples)-1, steps=len(samples), wall_ms=wall,
                native_ms=math.fsum(t[1] for t in samples), steps_s=len(samples)*1000/wall)


def windows(samples, segment):
    check(segment > 0 and samples)
    return (summary(samples[:1], 1),
            [summary(samples[i:i+segment], i+1) for i in range(1, len(samples), segment)])


def telemetry(lines, plan, ane):
    out = dict(projections=0, batches=0, evaluated=0, placed=0, compared=0, blocks=0,
               drop64=0, drop32=0, core_us=0.0)
    ready, pending, dispatched = False, set(), set()
    if plan != "off":
        mode, rows, minimum, target = plan.split("/")
        skip = mode in ("split", "split-sg")
        check(ane and (skip or mode in ("shadow", "shadow-sg")))
        target, _, gain = target.partition("@")
        gain, rows, minimum = int(gain or 0), int(rows), int(minimum)
        chosen = dict(tuple(map(int, t.split(":"))) for t in target.split(","))
        check(0 < minimum <= rows <= 2048 and chosen)
    for line in lines:
        m = re.fullmatch(r"\[qwen4 mixed ane\] (\d+) CoreML projections completed", line)
        if m:
            check(int(m[1]) > 0)
            out["projections"] += int(m[1])
        if not line.startswith("[ht35] "):
            continue
        check(plan != "off")
        kind, *fields = line[7:].split()
        data = dict(item.split("=", 1) for item in fields)
        check(len(data) == len(fields))
        if kind == "ready":
            check(not ready and data["mode"] == mode.split("-")[0] and int(data["rows"]) == rows
                  and int(data["min"]) == minimum and int(data["gain"]) == gain
                  and int(data["explicit_sigmoid"]) == int(mode.endswith("-sg")))
            ready = True
            continue
        check(ready)
        if kind == "batch_done":
            check(pending)
            out["batches"] += 1
            pending.clear()
            continue
        check(kind == mode.split("-")[0])
        layer, slot, tokens, expert, n, evaluated, placed, compared, blocks, gpu, d64, d32 = (
            int(data[k]) for k in "layer slot tokens expert count evaluated placed compared blocks gpu_rows drop64 drop32".split())
        check((layer, slot) not in pending and chosen.get(layer) == expert and int(data["gain"]) == gain)
        check(0 <= slot < 3 and 0 <= n <= tokens <= 2048)
        pending.add((layer, slot))
        actual = n if minimum <= n <= rows else 0
        check(evaluated == actual and placed == (actual if skip else 0)
              and compared == (0 if skip else actual) and gpu == tokens*8-placed)
        height = min(512, rows)
        check(blocks == (actual+height-1)//height and d64 == placed//64+int(placed%64 > 32)
              and d32 == int(0 < placed%64 <= 32))
        duration = float(data["core_us"])
        check(math.isfinite(duration) and duration >= 0)
        if evaluated:
            dispatched.add(layer)
        for k in ("evaluated", "placed", "compared", "blocks", "drop64", "drop32"):
            out[k] += int(data[k])
        out["core_us"] += duration
    check((out["projections"] > 0) == ane)
    if plan != "off":
        check(ready and not pending and out["batches"] and out["blocks"] and out["evaluated"])
    out.update(ready=ready, dispatched_layers=sorted(dispatched))
    return out


def report(stdout, stderr, args, raw):
    count = len(raw)//4
    lines = [s.split() for s in stdout.splitlines() if s.startswith("REPLAY_")]
    check(len(lines) == count-args.prefix_len+2)
    header, load, layers, limit, pos = lines[0]
    check(header == "REPLAY_OK" and int(pos) == count and int(limit) >= count and int(layers) > 0)
    check(math.isfinite(float(load)) and float(load) >= 0)
    check(all(len(row) == 3 and row[0] == "REPLAY_MS" for row in lines[1:]))
    samples = [(float(row[1]), float(row[2])) for row in lines[1:]]
    prefill, decode = samples[0], samples[1:]
    check(all(x >= 0 and math.isfinite(x) for x in prefill) and prefill[0] > 0)
    first, parts = windows(decode, args.segment)
    ane = args.ane_models != "off"
    return dict(protocol=1, stream_sha256=validate(raw, args.prefix_len, args.segment, args.context),
                input_count=count, prefix_len=args.prefix_len, context=int(limit), layers=int(layers),
                native="Qwen4 mixed 6/8-bit g64 + PEFT KV16", ane_rows=args.ane_rows if ane else 0,
                plan=args.ht35, dispatch=telemetry(stderr.splitlines(), args.ht35, ane),
                load_ms=float(load), prefill_ms=prefill[0], prefill_native_ms=prefill[1],
                first_decode=first, later_segments=parts, decode=summary(decode, 1))


def run(args):
    if args.synthetic is not None:
        check(1 <= args.synthetic <= 50000)
        raw = b"".join(struct.pack("<i", 256+(i*7919)%16001) for i in range(args.synthetic))
    else:
        with open(args.tokens_file, "rb") as f:
            data = f.read(1048577)
        check(len(data) <= 1048576)
        raw = canonical(data, args.format)
    validate(raw, args.prefix_len, args.segment, args.context)
    check(256 <= args.ane_rows <= 512 and not args.ane_rows % 16)
    if args.check_only:
        return dict(offline=True, input_count=len(raw)//4, prefix_len=args.prefix_len,
                    stream_sha256=hashlib.sha256(raw).hexdigest())
    check(args.model and args.peft and args.ane_models)
    env = os.environ.copy()
    for name in ("LUNAMICA_LOCAL", "MOMETAL_QWEN4_DUMP", "MOMETAL_QWEN4_PROFILE",
                 "MOMETAL_QWEN4_ANE_PROFILE", "MOMETAL_QWEN4_CHUNK", "LUNAMICA_HT35"):
        env.pop(name, None)
    env["LUNAMICA_OUTPUT_PEFT"] = str(Path(args.peft).resolve(strict=True))
    ane_dir = "off"
    if args.ane_models != "off":
        check(args.ane_models not in ("auto", "none"))
        ane_dir = str(Path(args.ane_models).resolve(strict=True))
        env.update(LUNAMICA_MIXED_ANE="1", MOMETAL_QWEN4_ANE_PROFILE="1")
        # Set the same baseline kernels for both ANE arms, preserving
        # explicit caller choices. HT35 requires shared-expert overlap.
        for name in ("LUNAMICA_MIXED_ANE_SHARED", "LUNAMICA_MIXED_TILE", "LUNAMICA_FAST_MOE"):
            env.setdefault(name, "1")
    if args.ht35 != "off":
        check(ane_dir != "off" and args.ht35.startswith(("split/", "split-sg/", "shadow/", "shadow-sg/")))
        env["LUNAMICA_HT35"] = args.ht35
        for name in ("LUNAMICA_MIXED_ANE_SHARED", "LUNAMICA_MIXED_TILE", "LUNAMICA_FAST_MOE"):
            check(env[name] == "1")
    cmd = [str(Path(args.bin).resolve(strict=True)), str(Path(args.model).resolve(strict=True)), ane_dir,
           str(args.ane_rows), str(args.prefix_len), str(args.context)]
    proc = subprocess.run(cmd, input=raw, capture_output=True, env=env)
    stderr = proc.stderr.decode("utf-8", "replace")
    if proc.returncode:
        phase = re.search(r"^REPLAY_ERROR ([a-z-]+)$", stderr, re.M)
        raise RuntimeError(phase[1] if phase else "native-process")
    for key, message in (("LUNAMICA_HT35_TAIL", "[qwen4] HT35 mixed BM32 routed tiles"),
                         ("LUNAMICA_HT35_WIDE", "[qwen4] HT35 routed BM64 wide ready")):
        check((env.get(key) == "1") == (message in stderr))
    result = report(proc.stdout.decode("utf-8", "replace"), stderr, args, raw)
    result["source"] = "synthetic" if args.synthetic is not None else args.format
    keys = ("LUNAMICA_MIXED_TILE", "LUNAMICA_FAST_MOE", "LUNAMICA_MIXED_ANE_SHARED",
            "LUNAMICA_MIXED_ANE_LONG", "LUNAMICA_Q8_PREFILL", "LUNAMICA_Q8_REG",
            "LUNAMICA_FAST_HEAD", "LUNAMICA_HT35_DOWN_TG", "LUNAMICA_HT35_TAIL",
            "LUNAMICA_HT35_WIDE", "LUNAMICA_HT35_PROJ_WORKERS")
    result["flags"] = {k: env[k] if re.fullmatch("[0-9]{1,4}", env[k]) else "other"
                       for k in keys if k in env}
    result["binary_sha256"] = hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", default="build/ht35_replay")
    p.add_argument("--model")
    p.add_argument("--peft", default=os.getenv("LUNAMICA_OUTPUT_PEFT"))
    p.add_argument("--ane-models")
    p.add_argument("--ane-rows", type=int, default=512)
    p.add_argument("--ht35", default=os.getenv("LUNAMICA_HT35", "off"))
    p.add_argument("--prefix-len", type=int, required=True)
    p.add_argument("--segment", type=int, default=32)
    p.add_argument("--context", type=int, default=196608)
    p.add_argument("--format", choices=("i32le", "csv"), default="i32le")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokens-file")
    src.add_argument("--synthetic", type=int, metavar="TOTAL_IDS")
    p.add_argument("--check-only", action="store_true")
    try:
        print(json.dumps(run(p.parse_args()), allow_nan=False, sort_keys=True))
    except RuntimeError as exc:
        sys.exit("Fixed replay failed during " + str(exc))
    except (ValueError, OSError, KeyError, OverflowError):
        sys.exit("Invalid replay input, incomplete measurements, or missing dispatch evidence")


if __name__ == "__main__":
    main()
