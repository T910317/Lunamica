#!/usr/bin/env python3
"""Synthetic macOS 15+ projection checks. Use --offline for CPU-only ordering and deadline checks."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/lunamica"))
from ht35_compute_check import fixture


def offline(root):
    witness = root / "projection-witness"
    subprocess.run([
        "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Isrc/models/qwen4",
        "tests/ht35_projection_witness.cpp", "-o", witness
    ], check=True, cwd=ROOT)
    subprocess.run([witness], check=True, cwd=root, timeout=10)

    # Use a standalone test binary with the local launcher's argument shape.
    # It neither opens a port nor creates a Metal device.
    cli = root / "mometal"
    other = root / "embedded"
    subprocess.run([
        "clang++", "-std=c++20", "-mmacosx-version-min=15.0", "-fblocks", "-Wall", "-Wextra", "-Werror",
        "-DHT35_PROJECTION_TEST", "-Isrc/models/qwen4", "tests/ht35_projection.cpp", "-o", cli
    ], check=True, cwd=ROOT)
    shutil.copy2(cli, other)
    base = {k: v for k, v in os.environ.items() if not k.startswith("LUNAMICA_")}
    base.update(LUNAMICA_LOCAL="1", LUNAMICA_HT35="census", LUNAMICA_HT35_LOCAL_DEADLINE_PID="self",
                LUNAMICA_HT35_PROJ_WORKERS="1", LUNAMICA_HT35_LOCAL_DEADLINE="1")

    def run(case, executable=cli, verb="serve", host="127.0.0.1", **changes):
        env = {k: v for k, v in (base | changes).items() if v is not None}
        env["PROJECTION_CASE"] = case
        before = time.monotonic()
        p = subprocess.run([executable, verb, "fixture", "--model-name", "lunamica-qwen4",
                            "--host", host, "--port", "8089"], cwd=root, env=env, timeout=4)
        expected = {"hang": 124, "watch-hang": 125}.get(case, 0)
        assert p.returncode == expected, (case, changes, p.returncode)
        if expected:
            assert time.monotonic() - before >= (0.19 if expected == 124 else 0.47), "deadline fired before grace"

    for case in ("hang", "active", "idle", "no-writer", "gone", "reuse", "again",
                 "published", "revoked", "late-enable", "unbounded"):
        run(case)
    for key, value in [
        ("LUNAMICA_LOCAL", "0"), ("LUNAMICA_APP_PARENT", ""), ("LUNAMICA_HT35", ""),
        ("LUNAMICA_HT35_LOCAL_DEADLINE", "01"), ("LUNAMICA_HT35_LOCAL_DEADLINE_PID", "0"),
        ("LUNAMICA_HT35_LOCAL_DEADLINE", None), ("LUNAMICA_HT35_LOCAL_DEADLINE_PID", None),
        ("LUNAMICA_HT35_PROJ_WORKERS", "2"),
    ]:
        run("disabled", **{key: value})
    run("disabled", executable=other)
    run("disabled", verb="run")
    run("disabled", host="0.0.0.0")
    print("PASS local projection deadline, stale generation, drain, scope and PID guards")
    for k in ("LUNAMICA_HT35", "LUNAMICA_HT35_PROJ_WORKERS", "LUNAMICA_HT35_LOCAL_DEADLINE"):
        base.pop(k)
    base.update(LUNAMICA_LOCAL_ANE_PID="self", LUNAMICA_MIXED_ANE="1")
    for case in ("hang", "gone", "released", "done", "revoked", "late", "unwind"):
        run("watch-" + case)
    for key, value in [("LUNAMICA_LOCAL", "0"), ("LUNAMICA_MIXED_ANE", None),
                       ("LUNAMICA_LOCAL_ANE_PID", None), ("LUNAMICA_LOCAL_ANE_PID", "0")]:
        run("watch-disabled", **{key: value})
    run("watch-disabled", executable=other)
    run("watch-disabled", verb="run")
    run("watch-disabled", host="0.0.0.0")
    print("PASS pair/triple prefill watchdog, healthy, stale, late-release and process guards")


def build(probe):
    subprocess.run([
        "clang++", "-std=c++20", "-mmacosx-version-min=15.0", "-fobjc-arc", "-O1",
        "-DHT35_PROJECTION_TEST", "-Wl,-dead_strip", "-Isrc/core", "-Isrc/ane", "-Isrc/models/qwen4",
        "tests/ht35_projection.mm", "src/models/qwen4/qwen4_ane.mm", "src/ane/ane_runtime.mm",
        "src/ane/ane_builder.mm", "-framework", "Foundation", "-framework", "CoreML",
        "-framework", "Metal", "-framework", "CoreVideo", "-framework", "IOSurface", "-o", probe
    ], check=True, cwd=ROOT)


def check(probe, root):
    bundle = fixture(root)
    for kind in ("in", "sh", "out"):
        shutil.copytree(bundle, root / f"L0_{kind}_f16.mlmodelc")
    for width, route in [(None, True), (1, False), (0, True), (4, True), (1, True), (2, True), (3, True)]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LUNAMICA_", "MOMETAL_", "MM_NIGHT_"))}
        if route:
            env["LUNAMICA_HT35"] = "census"
        if width is not None:
            env["LUNAMICA_HT35_PROJ_WORKERS"] = str(width)
        proc = subprocess.run([probe, root], env=env, cwd=root, text=True, timeout=40, capture_output=True)
        if not route or width in (0, 4):
            assert proc.returncode == 1 and "LUNAMICA_HT35_PROJ_WORKERS requires" in proc.stderr, proc
            continue
        if proc.returncode != 0:
            raise AssertionError((proc.returncode, proc.stdout, proc.stderr))
        batches = [dict(x.split("=") for x in line.split()[1:])
                   for line in proc.stderr.splitlines() if line.startswith("[ht35-proj] ")]
        if width is None:
            assert not batches
            assert "[qwen4-stall] lanes=3 cb=12/30" in proc.stderr
            assert "[qwen4-stall] slot=2 writer=1 layer=0 kind=2" in proc.stderr
            assert "PRIVATE_CALLBACK_DETAIL" not in proc.stderr and "PRIVATE_CALLBACK_DETAIL" not in proc.stdout
            assert "[qwen4-async] slot=0 layer=0 kind=0" in proc.stderr and "sub=0 class=3" in proc.stderr
            assert "[qwen4-drain] outstanding=1 cancelled=1" in proc.stderr
            for phase, slot in (("stall", 2), ("drain", 0)):
                line, = [line for line in proc.stderr.splitlines()
                         if line.startswith(f"[qwen4-{phase}] async_slot={slot} ")]
                trace = dict(pair.split("=") for pair in line.split()[1:])
                assert all(value.isdecimal() for value in trace.values()), trace
                # A held callback has entered and validated, even though its
                # writer is still live. Inline completion may precede return.
                assert all(trace[k] == "1" for k in ("subs", "left", "started", "entered", "validated")), trace
                assert all(trace[k] == "0" for k in ("finished", "duplicate", "skipped", "submit_error")), trace
            assert "PASS async cancellation" in proc.stdout and "1 pack runs still in flight" in proc.stderr, proc
            print(proc.stdout.strip())
            continue
        assert len(batches) == 8 and "PASS projection" in proc.stdout, proc
        for t in batches:
            assert int(t["workers"]) == width and 0 <= int(t["peak"]) <= width
            assert int(t["subblocks"]) == int(t["calls"]) + int(t["cancelled"])
            assert int(t["calls"]) == int(t["completed"]) + int(t["failed"])
            assert int(t["failed"]) == sum(int(t[k]) for k in ("service_failed", "backing_failed", "exceptions"))
            assert int(t["submitted"]) >= int(t["queued"]) and float(t["queue_us"]) >= 0
            assert t["overlap"] == t["retries"] == "0"
        assert all(batches[i]["completed"] == "9" for i in (0, 1, 7))
        assert batches[1]["peak"] == "1"  # Three slots target the same MLModel.
        assert all(t["failed"] == "1" and t["cancelled"] == "2" for t in batches[2:6])
        assert batches[4]["backing_failed"] == batches[5]["service_failed"] == "1"
        assert batches[6]["cancelled"] == "5"
        print(f"PASS workers={width} peak={batches[0]['peak']} same_model_peak={batches[1]['peak']} "
              f"failures=4 skipped_on_cancel={batches[6]['cancelled']}")

    # Mimic only the local launcher's command shape in a disposable child.
    # This executable runs the fixture above. It never starts a server.
    isolated = root / "deadline"
    isolated.mkdir()
    cli = isolated / "mometal"
    shutil.copy2(probe, cli)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LUNAMICA_", "MOMETAL_", "MM_NIGHT_"))}
    env.update(LUNAMICA_LOCAL="1", LUNAMICA_HT35="census", LUNAMICA_HT35_PROJ_WORKERS="1",
               LUNAMICA_HT35_LOCAL_DEADLINE="1")
    proc = subprocess.run([cli, "serve", root, "--model-name", "lunamica-qwen4",
                           "--host", "127.0.0.1", "--port", "8089"], cwd=root, env=env,
                          text=True, timeout=15, capture_output=True)
    assert proc.returncode == 124, proc
    print("PASS cancelled held projection exits 124 without publishing unfinished output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        offline(root)
        if not args.offline:
            probe = root / "projection"
            build(probe)
            check(probe, root)
