#!/usr/bin/env python3
"""Offline two-layer HT01 regression through the production build-ane and verify CLI.

    python3 -B tests/ht01/mini_ane.py build/mometal [--extended] [--dump]

Needs Apple Silicon, Metal, Core ML and a sparse-file-capable temporary volume.
No tokenizer, server, network, external model or adapter. The profile proves
dispatch through the Core ML path. Hardware placement needs separate telemetry.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import mini_model as mini

MARKER = 7
PROBES = (17, 19, 21, 23)  # GDN, indexed attention, shared MoE, routed MoE
LOADED = "[qwen4] ANE prefill: 4 packs (f16, 256 rows, out)"
PROFILE = re.compile(r"\[qwen4 ane profile\] (\d+\+\d+(?:\+\d+)?) tok: span ")
CASES = {
    639: [], 640: ["320+320"], 641: ["321+320"],
    4097: ["1536+1536+1025"], 6145: ["2048+2048+2048"],  # one GPU row left
}
EXTRA = {
    2051: ["1026+1025"], 2052: ["1026+1026"], 4096: ["2048+2048"],
    6144: ["2048+2048+2048"], 6785: ["2048+2048+2048", "321+320"],
}


def nonzero_branches(w, config):
    """Each branch writes to one disjoint group of 64 hidden features."""
    config.update(max_position_embeddings=196608, hidden_size=mini.HIDDEN,
                  shared_expert_intermediate_size=512)
    # Only the final prompt token doubles group 28. A stale or wrong last row
    # will violate the independent PEFT / mean-logit identity checked below.
    w.fill("model.embed_tokens.biases", 2, 1, first=MARKER * 32 + 28)

    def q8(name, value, rows=None, group=0):
        # These bytes have mean 128. The affine weight averages 'value',
        # but decoding nibbles, ignoring the bias or misreading K changes it.
        codes = bytes((0, 255, 129, 128)) * 16
        t = w.header[name + ".weight"]
        count, packed = t["shape"]
        k = packed * 4
        if t["dtype"] != "U32" or not 0 <= group < k // 64:
            raise ValueError(name)
        for row in range(count) if rows is None else rows:
            if not 0 <= row < count:
                raise ValueError(name)
            index = row * (k // 64) + group
            w.writes.append((t["data_offsets"][0] + index * 64, codes))
            w.fill(name + ".scales", value / 64, 1, first=index)
            w.fill(name + ".biases", -value, 1, first=index)

    gdn = "model.layers.0.linear_attn."
    q8(gdn + "in_proj_qkv", 1/64)
    q8(gdn + "in_proj_z", 1/32)
    for channel in range(8192):
        w.fill(gdn + "conv1d.weight", 1, 1, first=4 * channel + 3)
    # Both output projections read the second K=2048 slice of the MIL pack.
    q8(gdn + "out_proj", 1/128, range(64, 128), group=32)
    attn = "model.layers.1.self_attn."
    # Distinct scales make an incorrect packed channel offset observable.
    for name, scale in (("q_proj", 1/64), ("k_proj", 1/128), ("v_proj", 1/32),
                        ("indexer.index_qk_proj", 1/256)):
        q8(attn + name, scale)
    q8(attn + "o_proj", 1/256, range(128, 192), group=32)

    mlp = "model.layers.0.mlp."
    for name in ("gate_proj", "up_proj"):
        q8(mlp + "shared_expert." + name, 1/32, range(64))
        # One active neuron in each routed expert. A tie in the BF16 router
        # can select any eight experts without changing the expected signal.
        for expert in range(256):
            w.fill(mlp + "switch_mlp." + name + ".biases", 1/32, 1,
                   first=expert * 512 * 32)
    q8(mlp + "shared_expert.down_proj", 1/256, range(192, 256))
    for expert in range(256):
        for row in range(256, 320):
            w.fill(mlp + "switch_mlp.down_proj.biases", 1/32, 1,
                   first=(expert * 2048 + row) * 8)
    for group, token in enumerate(PROBES, start=1):
        # A probe is its group's mean minus the unmodified group 0's mean.
        w.fill("lm_head.biases", -1/64, 1, first=token * 32)
        w.fill("lm_head.biases", 1/64, 1, first=token * 32 + group)


def check_scores(result, peft, reference=None):
    top = result["top"]
    scores = dict(top)
    winner = mini.PATCH_TOKEN if peft else mini.BASE_TOKEN
    if (result["arch"] != "qwen4" or result["gpu_argmax"] != winner or
            len(scores) != 6 or len(top) != 6 or top[0][0] != winner or
            any(not math.isfinite(s) for s in scores.values()) or
            any(a[1] < b[1] for a, b in zip(top, top[1:]))):
        raise AssertionError(f"wrong first-token result: {result}")
    if any(scores.get(t, 0) <= 0.001 for t in PROBES) or scores.get(mini.BASE_TOKEN, 0) <= 0:
        raise AssertionError(f"missing branch or base logit: {top}")
    # 32 groups, four with a measured delta, group 28 doubled on the marker.
    # The existing rank-1 fixture adds exactly 2*x[0] to token 31.
    expected = 2 * (32 * scores[mini.BASE_TOKEN] - sum(scores[t] for t in PROBES)) / 33
    if peft:
        if not math.isclose(scores[winner], expected, abs_tol=1e-5):
            raise AssertionError(f"wrong PEFT magnitude or last row: {top}, expected {expected}")
    elif scores.get(mini.PATCH_TOKEN, 0) != 0 or top[-1][1] != 0:
        raise AssertionError(f"unexpected adapter logit: {top}")
    if reference is not None:
        for token in (*PROBES, mini.BASE_TOKEN, mini.PATCH_TOKEN):
            if token in reference and not math.isclose(scores[token], reference[token], abs_tol=0.002):
                raise AssertionError(f"token {token}: {scores[token]} vs GPU {reference[token]}")
    return scores


def check_dispatch(log, expected, peft=True, shared=False):
    # None means the packs must not load. [] means loaded but below threshold.
    loaded = [line for line in log.splitlines() if "[qwen4] ANE prefill:" in line]
    if expected is None:
        if loaded:
            raise AssertionError(f"unexpected pack load: {loaded}")
    elif len(loaded) != 1 or not loaded[0].startswith(
            "[qwen4] ANE prefill: 6 packs (f16, 256 rows, sh, out)" if shared else LOADED):
        raise AssertionError(f"missing or wrong pack family: {loaded}")
    actual = PROFILE.findall(log)
    if actual != (expected or []) or log.count("[qwen4 ane profile]") != len(actual):
        raise AssertionError(f"unexpected dispatch {actual}, expected {expected}")
    if ("f16 KV" not in log or ("native lm_head PEFT enabled" in log) != peft or
            "ANE prefill unavailable" in log or "GPU only" in log):
        raise AssertionError("KV16, PEFT or fallback status mismatch")


def check_rejection(process, reason):
    if (process.returncode != 1 or reason not in process.stderr or process.stdout.strip() or
            "[qwen4 ane profile]" in process.stderr):
        raise AssertionError(f"expected rejection containing {reason!r}, got {process.returncode}\n"
                             f"{process.stdout}\n{process.stderr}")


def run(executable, root, extended=False, dump=False, routing=False):
    model, adapter, packs = root / "model", root / "adapter", root / "packs"
    mini.create_model(model, customize=nonzero_branches)
    mini.create_adapter(adapter)
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("LUNAMICA_", "MOMETAL_", "MM_NIGHT_"))}
    clean.update(HOME=str(root), TMPDIR=str(root), MOMETAL_NO_BINARCHIVE="1",
                 MOMETAL_QWEN4_ANE_PROFILE="1")

    def invoke(args, opt=True, peft=True, rejection=None, dump_dir=None):
        env = clean.copy()
        if routing:
            env.update(LUNAMICA_FAST_MOE="1", LUNAMICA_MIXED_TILE="1", LUNAMICA_MIXED_ANE_SHARED="1",
                       LUNAMICA_MIXED_ANE_LONG="1", LUNAMICA_FAST_HEAD="1")
        if opt:
            env["LUNAMICA_MIXED_ANE"] = "1"
        if peft:
            env["LUNAMICA_OUTPUT_PEFT"] = str(adapter)
        if dump_dir:
            dump_dir.mkdir()
            env.update(MOMETAL_QWEN4_DUMP=str(dump_dir), MOMETAL_QWEN4_DUMP_LAST="1")
        proc = subprocess.run([executable, *args], cwd=root, env=env, text=True,
                              capture_output=True, timeout=300)
        if rejection:
            check_rejection(proc, rejection)
            print(f"PASS rejected {rejection}", flush=True)
        elif proc.returncode:
            raise RuntimeError(f"{args[0]} exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        return proc

    build = ["build-ane", model, "--out", packs, "--ane-rows", "256", "--format"]
    invoke([*build, "f16"], opt=False, rejection="LUNAMICA_MIXED_ANE=1")
    invoke([*build, "i8"], rejection="and f16")
    invoke([*build, "f16"])
    for layer in (0, 1):
        for kind in ("in", "out"):
            bundle = packs / f"L{layer}_{kind}_f16.mlmodelc"
            for required in ("model.mil", "mometal.sum"):
                if not (bundle / required).is_file():
                    raise AssertionError(f"incomplete pack: {bundle}/{required}")
    print("PASS built both layers' input and output packs", flush=True)

    def verify(n=640, *, directory=packs, peft=True, opt=True, tag="f16", kv="16", rows="256",
               pld=False, rejection=None, reference=None, capture=False):
        ids = [mini.PROMPT_TOKEN] * (n - 1) + [MARKER]
        args = ["verify", model, "--tokens", ",".join(map(str, ids)), "--top", "6",
                "--max-seq", "196608", "--no-dflash", "--mtp", "off", "--no-loop",
                "--kv-bits", kv, "--no-ane-share", "--ane-tag", tag, "--ane-rows", rows,
                "--ane-models", directory]
        if not pld:
            args.append("--no-pld")
        dump_dir = root / f"dump-{n}" if capture else None
        proc = invoke(args, opt, peft, rejection, dump_dir)
        if rejection:
            return
        expected = {**CASES, **EXTRA}[n] if directory == packs else None
        try:
            if expected is not None and routing and n <= 4096:
                expected = []
            check_dispatch(proc.stderr, expected, peft, routing)
            actual = [int(v) for v in re.findall(r"\[qwen4 mixed ane\] (\d+) CoreML",proc.stderr)]
            wanted = []
            for group in expected or []:
                chunks = [int(part) for part in group.split("+")]
                wanted.append(2 * sum(((x+255)//256) * (len(chunks)-1+int(routing and x>=1536)) for x in chunks))
            if actual != wanted:
                raise AssertionError(f"expected {wanted} pack completions, got {actual}")
            result = json.loads(proc.stdout)
            scores = check_scores(result, peft, reference)
            if capture:
                data = (dump_dir / "f0_tokens.i32").read_bytes()
                if data != struct.pack(f"<{n}i", *ids):
                    raise AssertionError("prefill dump token order mismatch")
                mini.check_ids(dump_dir / "f0_argmax.i32", n, mini.PATCH_TOKEN)
                row = (dump_dir / "f0_logits.f32").read_bytes()
                if len(row) != 4 * mini.VOCAB:
                    raise AssertionError("wrong number of kept logits")
                for token, expected_score in scores.items():
                    actual = struct.unpack_from("<f", row, 4 * token)[0]
                    if not math.isclose(actual, expected_score, abs_tol=1e-6):
                        raise AssertionError(f"dump disagrees with returned score for token {token}")
        except (ValueError, KeyError, AssertionError) as exc:
            raise AssertionError(f"rows={n} packs={directory} peft={peft}: {exc}\n{proc.stderr}") from exc
        print(f"PASS rows={n} opt={opt} peft={peft} loaded={expected is not None} "
              f"dispatch={expected} dump={capture} top={result['top']}", flush=True)
        return scores

    verify(opt=False, rejection="LUNAMICA_MIXED_ANE=1")
    for invalid in ({"peft": False}, {"tag": "i8"}, {"kv": "8"}, {"pld": True}):
        verify(**invalid, rejection="mixed ANE requires f16 packs, KV16, --no-pld and output PEFT")
    verify(rows="512", rejection="build metadata does not match")
    checksum = packs / "L0_in_f16.mlmodelc" / "mometal.sum"
    original = checksum.read_bytes()
    try:
        checksum.write_bytes(original + b"invalid")
        verify(rejection="contents do not match mometal.sum")
    finally:
        checksum.write_bytes(original)

    baseline = verify(directory="off", opt=False, peft=False)
    gpu = verify(directory="off", opt=False)
    for token in (*PROBES, mini.BASE_TOKEN):
        if baseline[token] != gpu[token]:
            raise AssertionError(f"adapter changed unrelated logit {token}")
    verify(directory="auto", opt=False, reference=gpu)
    verify(directory="auto", opt=True, reference=gpu)
    for n in sorted({**CASES, **(EXTRA if extended else {})}):
        ref = gpu if n == 640 else verify(n, directory="off", opt=False)
        verify(n, reference=ref, capture=dump and n in (641, 4097))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="integrated mometal CLI")
    parser.add_argument("--extended", action="store_true", help="QSA, exact boundaries and triple followed by pair")
    parser.add_argument("--dump", action="store_true", help="also check every argmax on 641 and 4097 rows (slower)")
    parser.add_argument("--routing", action="store_true", help="long dispatch only, include eligible shared experts")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ht01-ane-") as tmp:
        run(args.executable.resolve(strict=True), Path(tmp).resolve(), args.extended, args.dump, args.routing)
    print("PASS synthetic HT01 mixed Core ML dispatch and PEFT. Full checkpoint and ANE placement untested.")


if __name__ == "__main__":
    main()
