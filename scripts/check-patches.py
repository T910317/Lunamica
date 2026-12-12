"""Check the source lineage without requiring last night's local directory."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = "afdfa90d736e86aa61b08210e5989818dd958982"
parser = argparse.ArgumentParser()
parser.add_argument("--originals", type=Path, help="optional local patch archive")
args = parser.parse_args()
records = json.loads((root / "docs/research/patches.json").read_text())


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=root).decode().strip()


for version, entry in records.items():
    sha = entry["sha"]
    if git("rev-parse", sha + "^{tree}") != entry["tree"]:
        raise ValueError(version)
    if entry["patch_sha256"] not in git("log", "-1", "--format=%B", sha):
        raise ValueError("missing provenance for " + version)
    if args.originals:
        path = (
            args.originals
            / ("arch" + ("" if version == "1" else version))
            / "night.patch"
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["patch_sha256"]:
            raise ValueError("patch digest mismatch for " + version)
        # Replay into an isolated temporary index, never touch the current checkout.
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
            for op in (
                ["read-tree", base],
                ["apply", "--cached", str(path.resolve())],
                ["diff", "--cached", "--exit-code", sha, "--", "src", "shaders"],
            ):
                subprocess.run(["git", *op], cwd=root, env=env, check=True)
    print(version, sha)
