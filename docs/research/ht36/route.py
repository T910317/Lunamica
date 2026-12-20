"""Offline HT36 replay. Reads measurements and optional local headers only. Never starts inference."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
KNOWN = {"qwen3_5": "dense", "qwen3_5_text": "dense",
         "qwen4_moe": "moe", "qwen4_moe_text": "moe", "lfm2": "mlx_only"}
LIMIT = 32 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(entries):
    obj = dict(entries)
    require(len(obj) == len(entries), "repeated header key")
    return obj


def split_k_risk(intermediate, value_width):
    # alpha.2 dense, tile cache enabled and no shared-MLP remapping.
    # Fused single-row projections may request LIN1_P even when the
    # generic registration threshold is not reached. Check before dispatch.
    return intermediate >= 6144 and value_width < 6144


def read_config(path):
    require(0 < path.stat().st_size <= LIMIT, "invalid metadata size")
    value = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(value, dict), "expected a JSON object")
    return value


def terminator(folder, cfg, text):
    prompt_meta = folder / "tokenizer_config.json"
    if not prompt_meta.is_file() or read_config(prompt_meta).get("eos_token") != "<|im_end|>":
        return "check manually"
    added = read_config(folder / "tokenizer.json").get("added_tokens", [])
    matches = [t for t in added if t.get("content") == "<|im_end|>"]
    if len(matches) != 1 or matches[0].get("special") is not True:
        return "check manually"
    item = matches[0].get("id")
    if type(item) is not int or item < 0 or sum(t.get("id") == item for t in added) != 1:
        return "check manually"
    eos = cfg.get("eos_token_id", text.get("eos_token_id"))
    if eos is None:
        return "check manually"
    return "listed" if item in (eos if isinstance(eos, list) else [eos]) else "missing in model stop IDs"


def inspect_local(folder):
    """Triage, not an acceptance test. Do not infer a model's architecture from its filename."""
    folder = Path(folder)
    cfg = read_config(folder / "config.json")
    arch = cfg.get("model_type")
    family = KNOWN.get(arch, "unknown")
    report = dict(model_type=arch, family=family, automatic=False)
    if family == "unknown" or cfg.get("model_file") or cfg.get("auto_map"):
        return dict(report, next_step="no audited loader")
    require((folder / "tokenizer.json").is_file(), "missing tokenizer")
    blobs = sorted(folder.glob("*.safetensors"))
    require(blobs, "missing weights")
    index_path = folder / "model.safetensors.index.json"
    if index_path.exists():
        mapping = read_config(index_path).get("weight_map", {})
        require(isinstance(mapping, dict) and mapping, "missing shard index")
        require(set(mapping.values()) == {f.name for f in blobs}, "shard list mismatch")
    else:
        require(len(blobs) == 1, "unindexed shards")
        mapping = {}
    seen = set()
    gate, alog = {}, {}
    for blob in blobs:
        require(blob.is_file(), "expected a shard file")
        spans = []
        with blob.open("rb") as fp:
            length = int.from_bytes(fp.read(8), "little")
            size = blob.stat().st_size - 8 - length
            require(0 < length <= LIMIT and size > 0, "invalid header size")
            header = json.loads(fp.read(length), object_pairs_hook=unique)
        require(isinstance(header, dict), "bad tensor header")
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            require(name not in seen, "duplicate tensor")
            seen.add(name)
            if mapping:
                require(mapping.get(name) == blob.name, "incorrect tensor location")
            start, end = entry["data_offsets"]
            require(type(start) is int and type(end) is int and
                    0 <= start <= end <= size, "invalid tensor extent")
            spans.append((start, end))
            shape = entry["shape"]
            require(isinstance(shape, list) and len(shape) <= 16 and
                    all(type(v) is int and 0 <= v <= size for v in shape), "bad shape")
            widths = {"U32": 4, "F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I32": 4, "I8": 1}
            width = widths.get(entry["dtype"])
            require(width and math.prod(shape) * width == end - start, "check tensor layout")
            linear = re.search(r"(?:^|\.)layers\.(\d+)\.linear_attn\.A_log$", name)
            if linear:
                index = int(linear.group(1))
                require(index not in alog, "ambiguous recurrent tensor")
                alog[index] = entry
            if name.endswith(("layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate_proj.scales")):
                role = name.rsplit(".", 1)[1]
                require(role not in gate, "ambiguous gate projection")
                gate[role] = entry
        offset = 0
        for start, end in sorted(spans):
            require(start == offset, "overlap or missing tensor data")
            offset = end
        require(offset == size, "tensor size mismatch")
    require(seen and (not mapping or seen == set(mapping)), "tensor index incomplete")
    if family == "moe":
        return dict(report, next_step="existing Qwen4 MoE checks including PEFT and native layout")
    if family == "mlx_only":
        return dict(report, next_step="separate MLX reference only")
    text = cfg.get("text_config", cfg)
    require(isinstance(text, dict), "invalid text configuration")
    q = cfg.get("quantization", cfg.get("quantization_config", {}))
    require(isinstance(q, dict), "invalid quantization")
    layout = (q.get("bits"), q.get("group_size"), q.get("mode", "affine"))
    if layout != (4, 64, "affine") or any(isinstance(v, dict) for v in q.values()):
        return dict(report, next_step="reference first, unverified quantization")
    h, i = text["hidden_size"], text["intermediate_size"]
    require(type(h) is int and h > 0 and h % 64 == 0 and type(i) is int and i > 0, "invalid shape")
    for role, width, types in [("weight", h // 8, ("U32",)), ("scales", h // 64, ("BF16", "F16"))]:
        meta = gate.get(role, {})
        require(meta.get("shape") == [i, width] and meta.get("dtype") in types,
                "configuration and first gate tensor disagree")
    heads, dim = text["linear_num_value_heads"], text["linear_value_head_dim"]
    require(type(heads) is int and type(dim) is int and min(heads, dim) > 0, "invalid value heads")
    layers, interval = text["num_hidden_layers"], text["full_attention_interval"]
    require(type(layers) is int and 0 < layers <= 1024 and type(interval) is int and interval > 0,
            "invalid layer geometry")
    expected = {k for k in range(layers) if (k + 1) % interval}
    require(expected == set(alog) and all(t["shape"] == [heads] for t in alog.values()),
            "recurrent tensor shape or layer mismatch")
    formats = sorted({entry["dtype"] for entry in alog.values()})
    value_width = heads * dim
    hazard = split_k_risk(i, value_width)
    next_step = "check split-K coverage before decode" if hazard else "compare fixed IDs with MLX"
    if set(formats) - {"BF16", "F32"}:
        next_step = "hold, unsupported A_log format"
    elif "F32" in formats:
        next_step = "hold F32 A_log, alpha.2 kernels expect BF16"
    return dict(report, hidden=h, intermediate=i, value_width=value_width,
                terminator=terminator(folder, cfg, text),
                alog_format=formats, check_tiled_single_row=hazard, next_step=next_step)


def pairs(path):
    records = {}
    with Path(path).open(encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            key = row["model"], int(row["tokens"]), int(row["round"])
            require(key not in records, "duplicate pair")
            require(key[0] and key[1] > 0 and key[2] >= 0 and
                    0 <= int(row["dispatched_rows"]) <= key[1], "invalid sample")
            for field in ("gpu_ms", "hf4_ms"):
                value = float(row[field])
                require(math.isfinite(value) and value > 0, "bad timing")
                row[field] = value
            records[key] = row
    return records


def blockers(long_rows, quality_rows, model):
    """Evaluate the recorded base build only. A win elsewhere cannot cancel a lost answer."""
    long = {(r["seed"], r["mode"]): r for r in long_rows if r["model"] == model}
    quality = {r["mode"]: r for r in quality_rows
               if r["model"] == model and r["variant"] == "orig"}
    seeds = {k[0] for k in long}
    if not seeds or not {"gpu", "hf4"} <= set(quality):
        return ["missing reference"]
    problems = []
    for seed in sorted(seeds):
        if any((seed, m) not in long for m in ("gpu", "hf4", "mlx")):
            return ["incomplete pairing"]
        for case in ("cold_ok", "follow_ok"):
            gpu, hf, ref = (long[seed, m][case] for m in ("gpu", "hf4", "mlx"))
            if ref == "1" and gpu != "1":
                problems.append("reference mismatch on long retrieval")
            if gpu == "1" and hf != "1":
                problems.append("lost long retrieval")
    for task, value in quality["gpu"].items():
        if task in ("model", "mode", "variant"):
            continue
        other = quality["hf4"].get(task, "")
        if value == "1" and other != "1":
            problems.append("lost case " + task)
        if value.startswith("http") or other.startswith("http"):
            problems.append("unsupported API option")
    return sorted(set(problems))


def historical_guard(model):
    def read(name):
        with (HERE / name).open(encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))
    return blockers(read("long.csv"), read("quality.csv"), model)


def replay(data, model, prompt, cached=0, phase="prefill", guard=None):
    """Return a candidate for experiments, not a permission to route a request."""
    require(type(prompt) is int and type(cached) is int and 0 <= cached <= prompt, "bad cache length")
    n = prompt - cached
    result = dict(model=model, new_tokens=n, automatic=False, timing_candidate=False)
    if guard:
        result["blockers"] = guard
    if n == 0 or phase != "prefill":
        return dict(result, advice="stay", reason="no fresh prefill")
    rows = [v for (m, t, _), v in data.items() if m == model and t == n]
    if len(rows) < 3:
        return dict(result, advice="stay", reason="no matching calibration")
    if not all(int(r["dispatched_rows"]) > 0 for r in rows):
        return dict(result, advice="stay", reason="no observed Core ML work")
    saved = [1 - r["hf4_ms"] / r["gpu_ms"] for r in rows]
    result["median_time_saved_pct"] = round(100 * statistics.median(saved), 2)
    if min(saved) <= 0 or statistics.median(saved) < .10:
        return dict(result, advice="stay", reason="unstable or small benefit")
    result["timing_candidate"] = True
    if guard is None or guard:
        return dict(result, advice="stay", reason="quality checks missing or blocked")
    if cached:
        return dict(result, advice="stay", reason="timed without prior KV, remeasure this context")
    return dict(result, advice="test_coreml", reason="measure memory and tail latency before use")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="inspect a local model without loading it")
    parser.add_argument("--sample", choices=["0.8B", "4B"])
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--cached", type=int, default=0)
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    args = parser.parse_args()
    if args.folder and args.sample:
        parser.error("choose either a local folder or a recorded sample")
    if args.folder:
        try:
            result = inspect_local(args.folder)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
            result = dict(automatic=False, next_step="hold, incomplete or inconsistent local model")
    else:
        model = args.sample or "4B"
        try:
            result = replay(pairs(HERE / "pairs.csv"), model, args.tokens,
                            args.cached, args.phase, historical_guard(model))
        except (OSError, ValueError, TypeError, KeyError, csv.Error):
            parser.error("check prompt lengths and the recorded CSV inputs")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
