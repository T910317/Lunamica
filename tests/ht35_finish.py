"""Check HT35 final-layer counts offline. --metal explicitly runs synthetic hardware tests."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "ht01"))
import mini_ane as fixture
import mini_model as mini

FULL = (2048, 2048, 2048)
TRIPLES = {4096: [], 4097: [(1536, 1536, 1025)], 6144: [FULL],
           6145: [FULL], 12288: [FULL, FULL]}
FIELDS = ("chunks", "moe_rows", "routed_slots", "shared_gpu_rows",
          "shared_ane_rows", "shared_calls", "shared_subblocks")
PROBES = (*fixture.PROBES, 25, 27)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def expected(n, enabled, shared):
    """Two layers, 256-row packs. Only terminal phase B can omit PACK_SH."""
    records, completed = [], []
    remaining = n
    for triple in TRIPLES[n]:
        remaining -= sum(triple)
        calls = sum(2 * ((m+255)//256) * (2+int(shared and m >= 1536)) for m in triple)
        if enabled:
            chunks = triple if remaining else triple[:2]
            external = [m for m in chunks if shared and m >= 1536]
            removed = sum((m+255)//256 for m in external)
            calls -= removed
            records.append((len(chunks), sum(chunks), 8*sum(chunks), sum(chunks)-sum(external),
                            sum(external), len(external), removed))
        completed.append(calls)
    return records, completed


def check_log(log, n, enabled, shared):
    records, counts = expected(n, enabled, shared)
    actual = []
    for line in log.splitlines():
        if line.startswith("[ht35-final]"):
            fields = [pair.split("=") for pair in line.split()[1:]]
            require(tuple(pair[0] for pair in fields) == FIELDS, "unexpected fields")
            actual.append(tuple(int(pair[1]) for pair in fields))
    require(actual == records, "wrong skipped work")
    observed = re.findall(r"\[qwen4 mixed ane\] (\d+) CoreML projections completed", log)
    require(list(map(int, observed)) == counts, "unmatched projection callback count")


def offline():
    # Fixed expectations independent of the calculation above.
    require(expected(4096, True, True) == ([], []), "short input")
    require(expected(4097, True, True) == ([(2, 3072, 24576, 0, 3072, 2, 12)], [80]), "4097")
    require(expected(6144, True, True) == ([(2, 4096, 32768, 0, 4096, 2, 16)], [128]), "6144")
    require(expected(6145, True, True) == ([(3, 6144, 49152, 0, 6144, 3, 24)], [120]), "6145")
    require(expected(12288, True, True)[1] == [120, 128], "two consecutive triples")
    require(expected(6144, True, False) == ([(2, 4096, 32768, 4096, 0, 0, 0)], [96]), "GPU shared")
    line = ("[qwen4 mixed ane] 128 CoreML projections completed\n"
            "[ht35-final] chunks=2 moe_rows=4096 routed_slots=32768 shared_gpu_rows=0 "
            "shared_ane_rows=4096 shared_calls=2 shared_subblocks=16")
    check_log(line, 6144, True, True)
    for invalid in (line.replace("128", "144"), line.replace("chunks=2", "chunks=3"),
                    line + " extra=0", line.splitlines()[0]):
        try:
            check_log(invalid, 6144, True, True)
        except AssertionError:
            continue
        raise AssertionError("accepted incorrect counters")
    print("PASS offline terminal and nonterminal counts, invalid counters rejected")


def nonzero_final(w, config):
    # The original two-layer fixture probes only the first MoE. Give the
    # last layer its own shared and routed probe so losing h2 is detectable.
    fixture.nonzero_branches(w, config)
    p = "model.layers.1.mlp."
    for name in ("gate_proj", "up_proj"):
        w.fill(p+"shared_expert."+name+".biases", 1/32, 1)
        for e in range(256):
            w.fill(p+"switch_mlp."+name+".biases", 1/32, 1, first=e*512*32)
    for row in range(320, 384):
        w.fill(p+"shared_expert.down_proj.biases", 1/32, 1, first=row*8)
        for e in range(256):
            w.fill(p+"switch_mlp.down_proj.biases", 1/32, 1, first=(e*2048+row+64)*8)
    for group, token in ((5, 25), (6, 27)):
        w.fill("lm_head.biases", -1/64, 1, first=token*32)
        w.fill("lm_head.biases", 1/64, 1, first=token*32+group)


def metal(binary, root, shared):
    model, adapter, packs = root/"model", root/"adapter", root/"packs"
    mini.create_model(model, customize=nonzero_final)
    mini.create_adapter(adapter)
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("LUNAMICA_", "MOMETAL_", "MM_NIGHT_"))}
    clean.update(HOME=str(root), TMPDIR=str(root), MOMETAL_NO_BINARCHIVE="1",
                 MOMETAL_SHADER_OVERRIDE_DIR=str(ROOT/"shaders"), MOMETAL_QWEN4_ANE_PROFILE="1",
                 LUNAMICA_MIXED_ANE="1", LUNAMICA_MIXED_ANE_LONG="1",
                 LUNAMICA_MIXED_ANE_SHARED=str(int(shared)), LUNAMICA_MIXED_TILE="1",
                 LUNAMICA_FAST_MOE="1", LUNAMICA_OUTPUT_PEFT=str(adapter))

    def invoke(cmd, extra):
        return subprocess.run([binary, *cmd], env={**clean, **extra}, cwd=root,
                              text=True, capture_output=True, timeout=300)

    build = invoke(["build-ane", model, "--out", packs, "--ane-rows", "256", "--format", "f16"], {})
    require(not build.returncode, "synthetic pack build failed")
    for n, shapes in TRIPLES.items():
        ids = [mini.PROMPT_TOKEN]*(n-1)+[fixture.MARKER]
        args = ["verify", model, "--tokens", ",".join(map(str, ids)), "--top", "8",
                "--max-seq", "196608", "--no-dflash", "--mtp", "off", "--no-loop",
                "--kv-bits", "16", "--no-ane-share", "--ane-tag", "f16",
                "--ane-rows", "256", "--ane-models", packs, "--no-pld"]
        for enabled in (False, True):
            proc = invoke(args, {"LUNAMICA_HT35_FINAL":"1"} if enabled else {})
            require(not proc.returncode, f"verification failed at {n} enabled={enabled}")
            fixture.check_dispatch(proc.stderr, ["+".join(map(str, shape)) for shape in shapes],
                                   peft=True, shared=shared)
            check_log(proc.stderr, n, enabled, shared)
            result = json.loads(proc.stdout)
            scores = dict(result["top"])
            require(result["gpu_argmax"] == mini.PATCH_TOKEN and len(scores) == 8, "wrong head")
            require(all(scores.get(k, 0) > 0.001 for k in PROBES), "missing branch or final MoE")
            expected_patch = 2*(32*scores[mini.BASE_TOKEN]-sum(scores[t] for t in PROBES))/33
            require(math.isclose(scores[mini.PATCH_TOKEN], expected_patch, abs_tol=1e-5), "wrong final row")
            if not enabled:
                baseline = result["top"]
            else:
                require(baseline == result["top"], "changed six-decimal top scores")
        if n == 6144:
            failed = invoke(args, {"LUNAMICA_HT35_FINAL":"1", "MOMETAL_QWEN4_TEST_THROW":"1"})
            require(failed.returncode and "test failure at layer 1" in failed.stderr
                    and "[ht35-final]" not in failed.stderr, "failure published success")
        print(f"PASS synthetic shared_ane={int(shared)} length={n}, counters and top scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", type=Path, metavar="MOMETAL_CLI")
    parser.add_argument("--gpu-shared", action="store_true")
    args = parser.parse_args()
    offline()
    if args.metal:
        with tempfile.TemporaryDirectory(prefix="ht35-finish-") as tmp:
            metal(args.metal.resolve(strict=True), Path(tmp).resolve(), not args.gpu_shared)
