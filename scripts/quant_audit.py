"""Offline precision audit for an MLX model directory. Reads config.json and
safetensors headers only; never loads, rewrites or requantizes weights.

Lists every quantized weight with its bits, group size, logical shape and
scale/bias dtype, checks that scales and biases are complete and consistent,
and classifies each entry against what the current native loader accepts.
Exit 0 for a clean precision inventory under the develop Q4 profile, 2 otherwise.
A clean inventory does not verify the model architecture or inference results.
"""

import argparse
import json
import os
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


# These are file storage widths, independent of the runtime precision verdict.
WIDTH = {"F64": 8, "I64": 8, "U64": 8, "U32": 4, "I32": 4, "F32": 4,
         "BF16": 2, "F16": 2, "U16": 2, "I16": 2, "U8": 1, "I8": 1, "BOOL": 1}


def unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def object_json(raw, name):
    try:
        obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_pairs)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{name}: invalid JSON ({exc})") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{name}: expected an object")
    return obj


def positive(n):
    return type(n) is int and n > 0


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
        remaining = os.fstat(f.fileno()).st_size - f.tell()
    header = object_json(text, path.name)
    header.pop("__metadata__", None)
    spans = []
    for key, meta in header.items():
        label = f"{path.name}: {key}"
        if not key or not isinstance(meta, dict):
            raise ValueError(f"{label}: expected tensor metadata")
        dtype, shape, span = (meta.get(k) for k in ("dtype", "shape", "data_offsets"))
        if not isinstance(dtype, str) or dtype not in WIDTH:
            raise ValueError(f"{label}: invalid or unknown dtype {dtype}")
        if (not isinstance(shape, list) or not all(positive(v) for v in shape)
                or (not shape and key.endswith((".weight", ".scales", ".biases")))):
            raise ValueError(f"{label}: invalid shape {shape}")
        if not isinstance(span, list) or len(span) != 2 or any(type(i) is not int or i < 0 for i in span):
            raise ValueError(f"{label}: invalid data_offsets {span}")
        nbytes = WIDTH[dtype]
        for dim in shape:
            nbytes *= dim
            if nbytes > remaining:
                raise ValueError(f"{label}: shape {shape} exceeds available data")
        if span[1] - span[0] != nbytes or span[1] > remaining:
            raise ValueError(f"{label}: data_offsets {span} disagree with {dtype} {shape} or file size")
        spans.append((*span, key))
    cursor = 0
    for start, end, key in sorted(spans):
        if start != cursor:
            raise ValueError(f"{path.name}: {key}: gap or overlap at byte {cursor}")
        cursor = end
    if cursor != remaining:
        raise ValueError(f"{path.name}: tensor data ends at {cursor}, file contains {remaining} bytes")
    return header


def load_tensors(model_dir):
    model_dir = Path(model_dir)
    # Mirror the native shard selection. A colocated adapter must not enter
    # the model inventory just because its file has a safetensors suffix.
    index = model_dir / "model.safetensors.index.json"
    mapping = None
    if index.exists():
        mapping = object_json(index.read_bytes(), index.name).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{index.name}: expected a nonempty weight_map")
        for key, file in mapping.items():
            if not key or not isinstance(file, str) or Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"{index.name}: invalid shard for {key}")
        files = [model_dir / name for name in sorted(set(mapping.values()))]
    else:
        files = sorted(p for p in model_dir.glob("*.safetensors") if p.is_file() and "mtp" not in p.name)
    if not files:
        raise ValueError(f"no *.safetensors in {model_dir}")
    tensors = {}
    for path in files:
        if not path.is_file():
            raise ValueError(f"missing shard {path.name}")
        for key, info in read_header(path).items():
            if key in tensors:
                raise ValueError(f"duplicate tensor {key} in {path.name}")
            if mapping is not None and mapping.get(key) != path.name:
                raise ValueError(f"{path.name}: {key} disagrees with weight_map")
            tensors[key] = dict(dtype=info["dtype"], shape=info["shape"])
    if mapping is not None:
        missing = mapping.keys() - tensors.keys()
        if missing:
            key = min(missing)
            raise ValueError(f"{mapping[key]}: indexed tensor {key} not found")
    return tensors


def quant_config(config):
    q = config.get("quantization")
    if q is None:
        q = config.get("quantization_config", {})
    if not isinstance(q, dict):
        raise ValueError("config.json: expected a quantization object")
    default, overrides = {}, {}
    fields = {"bits", "group_size", "mode"}
    for key, value in q.items():
        if key in fields:
            default[key] = value
        else:
            if value is not False and (not isinstance(value, dict) or not value or value.keys() - fields):
                raise ValueError(f"config.json: invalid quantization override {key}")
            overrides[key] = value
    for name, settings in [("default", default), *overrides.items()]:
        if settings is False:
            continue
        for key in ("bits", "group_size"):
            if key in settings and not positive(settings[key]):
                raise ValueError(f"config.json: {name} {key} must be a positive integer")
        if "mode" in settings and not isinstance(settings["mode"], str):
            raise ValueError(f"config.json: invalid {name} mode")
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


# This is a storage profile, not a complete model manifest. Match only
# known roles. Language model prefixes also occur inside VLM exports.
CPU_TABLE = re.compile(r"^(?:model\.embed_tokens|model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.(?:shards\.)?\d+)$")
EXPERT = re.compile(r"\.mlp\.switch_mlp\.(?:up|down|gate)_proj$")
PROJECTION = re.compile(
    r"(?:^lm_head|\.(?:input_mix_weight_(?:down|up)|block_inject_weight)|"
    r"\.linear_attn\.(?:in_proj_(?:qkv|a|b|z)|out_proj)|"
    r"\.self_attn\.(?:[qkvo]_proj|indexer\.index_qk_proj)|"
    r"\.mlp\.(?:shared_expert\.(?:up|down|gate)_proj|shared_expert_gate)|"
    r"\.ple\.(?:key|value)_proj)$"
)
BF16_ONLY = re.compile(r"\.(?:hc_norm|linear_attn\.(?:conv1d|norm)|self_attn\.(?:[qk]_norm|indexer\.[qk]_layernorm))$")
SIDE_MODULES = ("model.vision_tower.", "model.visual.", "vision_tower.", "visual.", "mtp.", "model.mtp.")


def storage_verdict(prefix, shape, dtype, bits=None, group=None, scale_dtype=None, *, folded=False):
    name = prefix[len("language_model."):] if prefix.startswith("language_model.") else prefix
    if name.startswith(SIDE_MODULES):
        return "out_of_scope", "not a text weight in the Qwen4 loader"
    cpu, expert, router = CPU_TABLE.match(name), EXPERT.search(name), ROUTER.search(name)
    matrix = cpu or PROJECTION.search(name) or router
    if expert and len(shape) != 3:
        return "unsupported", "routed expert weights require three dimensions"
    if matrix and len(shape) != 2:
        return "unsupported", "matrix weights require two dimensions"
    if REPACKED_TO_Q4.search(name) and shape[0] != 1:
        return "unsupported", "shared expert gate requires one output row"
    if BF16_ONLY.search(name) or (folded and name.endswith((".ple.norm_key", ".ple.norm_query", ".ple.norm_conv"))):
        if dtype != "BF16":
            return "unsupported", "loader requires BF16"
    if bits is None:
        if router and dtype != "BF16":
            return "unsupported", "dense router requires BF16"
        if (matrix or expert) and not router:
            return "unsupported", "loader requires a packed Q4 weight with scales and biases"
        return "supported", "dense storage"
    if group != 64:
        return "unsupported", f"group size {group} (loader expects 64)"
    if ROUTER.search(prefix) and bits in (4, 8):
        return "supported", "router dequantized to BF16"
    if REPACKED_TO_Q4.search(prefix) and bits == 8:
        return "requantized", "loader repacks 8-bit to Q4; precision would be lost"
    if bits == 4:
        if not cpu and scale_dtype != "BF16":
            return "unsupported", "Q4 profile requires BF16 scales and biases"
        return "supported", "Q4 g64"
    return "unsupported", f"{bits}-bit kernels not implemented"


def audit(model_dir):
    model_dir = Path(model_dir)
    config = object_json((model_dir / "config.json").read_bytes(), "config.json")
    try:
        default, overrides = quant_config(config)
    except ValueError as exc:
        return summarize([], [str(exc)])
    tensors = load_tensors(model_dir)
    rows, errors = [], []
    folded = any(k.endswith(".block_inject_weight.weight") for k in tensors)
    if not any(k.endswith(".weight") for k in tensors):
        errors.append("no .weight tensors to audit")
    for key in sorted(tensors):
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")]
        if not prefix:
            errors.append(f"{key}: empty module name")
            continue
        w = tensors[key]
        s, b = tensors.get(prefix + ".scales"), tensors.get(prefix + ".biases")
        if w["dtype"] in DENSE and s is None and b is None:
            if isinstance(overrides.get(prefix), dict):
                errors.append(f"{prefix}: quantized override on dense weight")
                continue
            status, note = storage_verdict(prefix, w["shape"], w["dtype"], folded=folded)
            rows.append(dict(name=prefix, kind="dense", dtype=w["dtype"], shape=w["shape"], status=status, note=note))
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
        bits, group = cfg["bits"], cfg["group_size"]
        mode = cfg.get("mode", "affine")
        problem = None
        if mode != "affine":
            problem = f"quantization mode {mode}"
        elif s["dtype"] not in SCALE_DTYPES or b["dtype"] != s["dtype"]:
            problem = f"scales {s['dtype']} / biases {b['dtype']}"
        elif s["shape"] != b["shape"]:
            problem = f"scales shape {s['shape']} != biases shape {b['shape']}"
        elif len(w["shape"]) not in (2, 3) or (
            (ROUTER.search(prefix) or REPACKED_TO_Q4.search(prefix)) and len(w["shape"]) != 2
        ):
            problem = f"unsupported packed weight shape {w['shape']}"
        elif s["shape"][:-1] != w["shape"][:-1]:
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
        status, note = storage_verdict(prefix, w["shape"], w["dtype"], bits, group, s["dtype"], folded=folded)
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
    ok = bool(status["supported"]) and not errors and status.keys() <= {"supported", "out_of_scope"}
    return dict(
        profile="qwen4-affine-q4-g64",
        loadable_without_precision_loss=ok,
        precision_mix=dict(sorted(mix.items())),
        status=dict(sorted(status.items())),
        errors=errors,
        blocked=[r for r in rows if r["status"] in ("unsupported", "requantized")],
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
        report = summarize([], [str(exc)])
    if not opt.all:
        report.pop("tensors")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["loadable_without_precision_loss"] else 2


if __name__ == "__main__":
    sys.exit(main())
