"""Opt-in Apple Silicon check with a tiny generated MIL program."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/lunamica"))
from ht35_compute_check import fixture


def main():
    with tempfile.TemporaryDirectory(prefix="local-projections-") as tmp:
        scratch = Path(tmp)
        probe = scratch / "test-probe"
        bundle = fixture(scratch)
        for family in ("in", "sh", "out"):
            shutil.copytree(bundle, scratch / f"L0_{family}_f16.mlmodelc")
        subprocess.run([
            "clang++", "-std=c++20", "-mmacosx-version-min=15.0", "-fobjc-arc", "-O1",
            "-DHT35_PROJECTION_TEST", "-Wl,-dead_strip", "-Isrc/core", "-Isrc/ane", "-Isrc/models/qwen4",
            "tests/local_projections.mm", "src/models/qwen4/qwen4_ane.mm", "src/ane/ane_runtime.mm",
            "src/ane/ane_builder.mm", "-framework", "Foundation", "-framework", "CoreML",
            "-framework", "Metal", "-framework", "CoreVideo", "-framework", "IOSurface", "-o", probe
        ], cwd=ROOT, check=True)
        base = dict(PATH=os.defpath, HOME=tmp, TMPDIR=tmp)
        opts = dict(LUNAMICA_MIXED_ANE="1", LUNAMICA_LOCAL="1", LUNAMICA_MIXED_ANE_SHARED="1")
        for env, mode in [({}, "async"), (dict(opts, LUNAMICA_HT35="census"), "async"), (opts, "all")]:
            subprocess.run([probe, scratch, mode], env={**base, **env}, cwd=scratch, check=True, timeout=75)


if __name__ == "__main__":
    main()
