"""Offline precision audit for an MLX model directory. Reads config.json and
safetensors headers only; never loads, rewrites or requantizes weights.

Lists every quantized weight with its bits, group size, logical shape and
scale/bias dtype, checks that scales and biases are complete and consistent,
and classifies each entry against what the current native loader accepts.
Exit 0 when every tensor loads at its stored precision, 2 otherwise.
"""

import argparse
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

MAX_HEADER = 64 << 20  # same cap as qwen4_load.mm
DENSE = {"BF16", "F16", "F32"}
SCALE_DTYPES = {"BF16", "F16", "F32"}
# Router gates are dequantized to BF16 at load time, so 4- and 8-bit both keep precision.
ROUTER = re.compile(r"\.mlp\.gate$")
# The loader repacks an 8-bit shared-expert gate to Q4: a silent precision loss.
REPACKED_TO_Q4 = re.compile(r"\.mlp\.shared_expert_gate$")


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name}: truncated safetensors header")
        (size,) = struct.unpack("<Q", raw)
        if size == 0 or size > MAX_HEADER:
            raise ValueError(f"{path.name}: invalid header length {size}")
        text = f.read(size)
        if len(text) != size:
            raise ValueError(f"{path.name}: truncated safetensors header")
    header = json.loads(text)
    header.pop("__metadata__", None)
    return header


def load_tensors(model_dir):
    model_dir = Path(model_dir)
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no *.safetensors in {model_dir}")
    tensors = {}
    for path in files:
        for key, info in read_header(path).items():
            if key in tensors:
                raise ValueError(f"duplicate tensor {key} in {path.name}")
            tensors[key] = dict(dtype=info["dtype"], shape=list(info["shape"]))
    return tensors


def quant_config(config):
    q = config.get("quantization") or config.get("quantization_config") or {}
    default = {k: q[k] for k in ("bits", "group_size", "mode") if k in q}
    overrides = {k: v for k, v in q.items() if isinstance(v, (dict, bool))}
    return default, overrides


def settings_for(prefix, default, overrides):
    """MLX writes per-module overrides keyed by module path; False means unquantized."""
    value = overrides.get(prefix)
    if value is False:
        return None
    if isinstance(value, dict):
        merged = dict(default)
        merged.update(value)
        return merged
    return dict(default) if default else None


def runtime_verdict(prefix, bits, group):
    if group != 64:
        return "unsupported", f"group size {group} (loader expects 64)"
    if ROUTER.search(prefix) and bits in (4, 8):
        return "supported", "router dequantized to BF16"
    if REPACKED_TO_Q4.search(prefix) and bits == 8:
        return "requantized", "loader repacks 8-bit to Q4; precision would be lost"
    if bits == 4:
        return "supported", "Q4 g64"
    return "unsupported", f"{bits}-bit kernels not implemented"


def audit(model_dir):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    tensors = load_tensors(model_dir)
    default, overrides = quant_config(config)
    rows, errors = [], []
    for key in sorted(tensors):
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")]
        w = tensors[key]
        s, b = tensors.get(prefix + ".scales"), tensors.get(prefix + ".biases")
        if w["dtype"] in DENSE and s is None and b is None:
            rows.append(dict(name=prefix, kind="dense", dtype=w["dtype"], shape=w["shape"], status="supported"))
            continue
        if w["dtype"] != "U32":
            errors.append(f"{prefix}: weight dtype {w['dtype']} is neither dense nor packed U32")
            continue
        missing = [n for n, t in (("scales", s), ("biases", b)) if t is None]
        if missing:
            errors.append(f"{prefix}: packed weight without {' and '.join(missing)}")
            continue
        cfg = settings_for(prefix, default, overrides)
        if not cfg or "group_size" not in cfg or "bits" not in cfg:
            errors.append(f"{prefix}: packed weight but config.json gives no bits/group_size")
            continue
        bits, group = int(cfg["bits"]), int(cfg["group_size"])
        mode = cfg.get("mode", "affine")
        problem = None
        if mode != "affine":
            problem = f"quantization mode {mode}"
        elif s["dtype"] not in SCALE_DTYPES or b["dtype"] != s["dtype"]:
            problem = f"scales {s['dtype']} / biases {b['dtype']}"
        elif s["shape"] != b["shape"]:
            problem = f"scales shape {s['shape']} != biases shape {b['shape']}"
        elif len(w["shape"]) < 2 or s["shape"][:-1] != w["shape"][:-1]:
            problem = f"weight shape {w['shape']} and scales shape {s['shape']} disagree on leading dims"
        if problem:
            errors.append(f"{prefix}: {problem}")
            continue
        logical_in = s["shape"][-1] * group
        words = w["shape"][-1]
        if words * 32 != logical_in * bits:
            errors.append(
                f"{prefix}: {words} words x 32 bits != {logical_in} inputs x {bits} bits "
                f"(config bits={bits}, group_size={group})"
            )
            continue
        status, note = runtime_verdict(prefix, bits, group)
        rows.append(
            dict(
                name=prefix,
                kind="quantized",
                bits=bits,
                group_size=group,
                logical_shape=w["shape"][:-1] + [logical_in],
                scale_dtype=s["dtype"],
                crosses_word=bits not in (1, 2, 4, 8, 16, 32),
                status=status,
                note=note,
            )
        )
    known = {r["name"] for r in rows}
    for key in tensors:
        for suffix in (".scales", ".biases"):
            if key.endswith(suffix) and key[: -len(suffix)] not in known:
                if not any(e.startswith(key[: -len(suffix)] + ":") for e in errors):
                    errors.append(f"{key}: no matching .weight")
    for name in overrides:
        if name not in known and not any(e.startswith(name + ":") for e in errors):
            errors.append(f"config.json override {name} matches no tensor")
    return summarize(rows, errors)


def summarize(rows, errors):
    mix = Counter(
        f"{r['bits']}-bit g{r['group_size']}" if r["kind"] == "quantized" else r["dtype"] for r in rows
    )
    status = Counter(r["status"] for r in rows)
    ok = not errors and status.keys() <= {"supported"}
    return dict(
        loadable_without_precision_loss=ok,
        precision_mix=dict(sorted(mix.items())),
        status=dict(sorted(status.items())),
        errors=errors,
        blocked=[r for r in rows if r["status"] != "supported"],
        tensors=rows,
    )


def main():
    arg = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg.add_argument("model_dir")
    arg.add_argument("--all", action="store_true", help="include every tensor, not only blocked ones")
    opt = arg.parse_args()
    try:
        report = audit(opt.model_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(loadable_without_precision_loss=False, errors=[str(exc)]), indent=2))
        return 2
    if not opt.all:
        report.pop("tensors")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["loadable_without_precision_loss"] else 2


if __name__ == "__main__":
    sys.exit(main())
