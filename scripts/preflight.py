"""Read-only macOS inventory for local inference benchmarks. No request to a model."""

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# A process name is evidence of a runtime, not proof of a loaded model.
NAMES = re.compile(
    r"^(?:mometal|lunamica|llama-server|llama-cli|ollama|splash|vllm|mlx_lm(?:\.server)?|omlx|llmster|LM Studio)$",
    re.I,
)
FORMATS = re.compile(
    r"(?i)\.(?:gguf|safetensors|onnx|mlmodel|pt|pth)$|\.mlmodelc/|/ggml-[^/]+\.bin$"
)


def run(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} exited {result.returncode}")
    return result.stdout


def parse_files(lines):
    weights = defaultdict(int)
    pid = None
    for line in lines:
        if line.startswith("p") and line[1:].isdigit():
            pid = int(line[1:])
        elif pid and line.startswith("n") and FORMATS.search(line[1:]):
            weights[pid] += 1
    return weights


def parse_listeners(lines):
    ports = defaultdict(set)
    pid = None
    for line in lines:
        if line.startswith("p") and line[1:].isdigit():
            pid = int(line[1:])
        elif pid and line.startswith("n"):
            value = line.rsplit(":", 1)[-1]
            if value.isdigit():
                ports[pid].add(int(value))
    return ports


def lms_count(raw):
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("unknown lms ps format")
    return len(payload)


def inventory():
    errors = []
    rows = []
    when = datetime.now().astimezone().isoformat(timespec="seconds")
    lms = shutil.which("lms") or str(Path.home() / ".lmstudio/bin/lms")
    count = None
    try:
        count = lms_count(run([lms, "ps", "--json"]))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        errors.append("lms unavailable or incompatible: " + type(exc).__name__)
    try:
        weights = parse_files(run(["/usr/sbin/lsof", "-nP", "-Fpn"]).splitlines())
        ports = parse_listeners(
            run(["/usr/sbin/lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-Fpn"]).splitlines()
        )
        for row in run(["ps", "-axo", "pid=,%cpu=,comm="]).splitlines():
            parts = row.split(None, 2)
            if len(parts) != 3:
                continue
            pid, cpu, executable = parts
            pid = int(pid)
            name = Path(executable).name
            if NAMES.fullmatch(name) or pid in weights or pid in ports:
                rows.append(
                    dict(
                        pid=pid,
                        process=name,
                        cpu_percent=float(cpu),
                        listen=sorted(ports[pid]),
                        model_file_refs=weights[pid],
                    )
                )
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        errors.append("process inspection incomplete: " + type(exc).__name__)
    return dict(time=when, lms_loaded=count, processes=rows, errors=errors)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "--require-empty-lms",
        action="store_true",
        help="fail if LM Studio is loaded or unknown",
    )
    opt = arg.parse_args()
    if sys.platform != "darwin":
        arg.error("requires macOS")
    state = inventory()
    print(json.dumps(state, indent=2))
    if opt.require_empty_lms and (state["lms_loaded"] != 0 or state["errors"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
