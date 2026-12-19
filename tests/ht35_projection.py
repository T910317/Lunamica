#!/usr/bin/env python3
"""Opt-in macOS 15+ synthetic integration test. Run python3 -B tests/ht35_projection.py."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/lunamica"))
from ht35_compute_check import fixture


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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe = root / "projection"
        build(probe)
        check(probe, root)
