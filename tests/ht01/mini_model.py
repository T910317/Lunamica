#!/usr/bin/env python3
"""Offline HT01 end-to-end regression with a sparse, synthetic two-layer model.

Build qwen4_e2e from the integrated checkout, then run
    python3 tests/ht01/mini_model.py build/qwen4_e2e [--long]

Needs Metal and a filesystem supporting sparse files. The weight file has
production matrix dimensions and ~2 GB logical size, but very few nonzero
pages. No downloaded checkpoint, tokenizer, adapter or Python packages.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


HIDDEN = 2048
VOCAB = 248320
BASE_TOKEN = 13
PATCH_TOKEN = 31
PROMPT_TOKEN = 42
DECODE_INPUTS = (13, 7)
KEEP_LOGITS = 128


def bf16(value):
    """All values used below are exactly representable in BF16."""
    return struct.pack("<f", value)[2:]


class SparseWeights:
    """Write one safetensors file, leaving all unspecified bytes zero."""

    def __init__(self):
        self.header = {}
        self.size = 0
        self.writes = []

    def tensor(self, name, shape, dtype="BF16"):
        size = math.prod(shape) * {"BF16": 2, "U32": 4}[dtype]
        self.header[name] = {
            "shape": shape,
            "dtype": dtype,
            "data_offsets": [self.size, self.size + size],
        }
        self.size += size

    def fill(self, name, value, count, first=0):
        tensor = self.header[name]
        start, end = tensor["data_offsets"]
        if tensor["dtype"] != "BF16" or first < 0 or start + 2 * (first + count) > end:
            raise ValueError(f"invalid BF16 write into {name}")
        self.writes.append((start + 2 * first, bf16(value) * count))

    def norm(self, name, width):
        self.tensor(name, [width])
        self.fill(name, 1.0, width)

    def affine(self, name, rows, cols, experts=None):
        # Q6 g64 for routed experts, Q8 g64 for dense and shared matrices.
        bits = 6 if experts else 8
        prefix = [experts, rows] if experts else [rows]
        self.tensor(name + ".weight", prefix + [cols * bits // 32], "U32")
        for suffix in (".scales", ".biases"):
            self.tensor(name + suffix, prefix + [cols // 64])

    def hyperconnection(self, name, final=False):
        self.norm(name + ".hc_norm.weight", 8192)
        self.tensor(name + ".input_mix_weight_down.weight", [256 if final else 260, 8192])
        self.tensor(name + ".input_mix_weight_up.weight", [8192, 256])

    def write(self, path):
        header = json.dumps(self.header, separators=(",", ":")).encode()
        header += b" " * (-(8 + len(header)) % 64)
        with path.open("xb") as output:
            output.write(struct.pack("<Q", len(header)))
            output.write(header)
            base = output.tell()
            output.truncate(base + self.size)
            for offset, data in self.writes:
                output.seek(base + offset)
                output.write(data)


def create_model(directory, *, customize=None):
    directory.mkdir()
    w = SparseWeights()
    w.affine("model.embed_tokens", VOCAB, HIDDEN)
    w.affine("lm_head", VOCAB, HIDDEN)
    # Each reachable token has an all-ones embedding. Every branch output
    # is zero, so the final head sees a positive constant vector x. Row 13
    # computes mean(x), and all other unmodified logits are zero.
    groups = HIDDEN // 64
    for token in {PROMPT_TOKEN, BASE_TOKEN, PATCH_TOKEN, *DECODE_INPUTS}:
        w.fill("model.embed_tokens.biases", 1.0, groups, first=token * groups)
    w.fill("lm_head.biases", 1 / HIDDEN, groups, first=BASE_TOKEN * groups)
    w.hyperconnection("model.hyper_connection_mixer", final=True)

    for layer in range(2):
        p = f"model.layers.{layer}."
        w.hyperconnection(p + "attn_hyper_connection")
        w.hyperconnection(p + "mlp_hyper_connection")
        w.tensor(p + "mlp.gate.weight", [256, HIDDEN])
        w.tensor(p + "mlp.shared_expert_gate.weight", [1, HIDDEN])
        for key, rows, cols in (
            ("gate_proj", 512, HIDDEN),
            ("up_proj", 512, HIDDEN),
            ("down_proj", HIDDEN, 512),
        ):
            w.affine(p + "mlp.switch_mlp." + key, rows, cols, experts=256)
            w.affine(p + "mlp.shared_expert." + key, rows, cols)

    gdn = "model.layers.0.linear_attn."
    w.tensor(gdn + "A_log", [32])
    w.tensor(gdn + "dt_bias", [32])
    w.norm(gdn + "norm.weight", 128)
    w.tensor(gdn + "conv1d.weight", [8192, 4, 1])
    for key in ("a", "b"):
        w.tensor(gdn + f"in_proj_{key}.weight", [32, HIDDEN])
    w.affine(gdn + "in_proj_qkv", 8192, HIDDEN)
    w.affine(gdn + "in_proj_z", 4096, HIDDEN)
    w.affine(gdn + "out_proj", HIDDEN, 4096)

    attn = "model.layers.1.self_attn."
    w.affine(attn + "q_proj", 8192, HIDDEN)
    w.affine(attn + "k_proj", 512, HIDDEN)
    w.affine(attn + "v_proj", 512, HIDDEN)
    w.affine(attn + "o_proj", HIDDEN, 4096)
    w.affine(attn + "indexer.index_qk_proj", 640, HIDDEN)
    for key in ("q", "k"):
        w.norm(attn + f"{key}_norm.weight", 256)
        w.norm(attn + f"indexer.{key}_layernorm.weight", 128)

    config = {
        "model_type": "qwen4_moe",
        "quantization": {"bits": 6, "group_size": 64, "mode": "affine"},
        "layer_types": ["linear_attention", "indexed_attention"],
        "num_hidden_layers": 2,
        "max_position_embeddings": 4096,
    }
    if customize is not None:
        customize(w, config)
    w.write(directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def create_adapter(directory):
    directory.mkdir()
    w = SparseWeights()
    # A selects x[0]. B contributes 2*x[0] to token 31 only.
    a = "base_model.model.lm_head.lora_A.weight"
    b = "base_model.model.lm_head.lora_B.weight"
    w.tensor(a, [1, HIDDEN])
    w.tensor(b, [VOCAB, 1])
    w.fill(a, 1.0, 1)
    w.fill(b, 2.0, 1, first=PATCH_TOKEN)
    w.write(directory / "adapter_model.safetensors")
    config = {
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "peft_type": "LORA",
        "r": 1,
        "lora_alpha": 1,
        "lora_dropout": 0,
        "target_modules": ["lm_head"],
        "inference_mode": True,
        "fan_in_fan_out": False,
        "modules_to_save": None,
        "auto_mapping": None,
        "bias": "none",
    }
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")


def check_ids(path, count, expected):
    ids = struct.unpack(f"<{count}i", path.read_bytes())
    for i, token in enumerate(ids):
        if token != expected:
            raise AssertionError(f"{path} row {i}: token {token}, expected {expected}")
    return ids


def check_logits(path, ids, enabled):
    """Check the actual logits, independently of the engine's argmax buffer."""
    digest = hashlib.sha256()
    zeros = bytes(4 * VOCAB)
    with path.open("rb") as data:
        for i, token in enumerate(ids):
            row = bytearray(data.read(4 * VOCAB))
            if len(row) != len(zeros):
                raise AssertionError(f"{path} row {i}: short read")
            digest.update(row)
            base = struct.unpack_from("<f", row, 4 * BASE_TOKEN)[0]
            patch = struct.unpack_from("<f", row, 4 * PATCH_TOKEN)[0]
            for idx in (BASE_TOKEN, PATCH_TOKEN):
                struct.pack_into("<f", row, 4 * idx, 0.0)
            expected = 2 * base if enabled else 0.0
            if not (math.isfinite(base) and base > 0 and patch == expected and row == zeros):
                raise AssertionError(f"{path} row {i}: unexpected logits {base=}, {patch=}")
            # All other logits were verified to be zero.
            if (PATCH_TOKEN if patch > base else BASE_TOKEN) != token:
                raise AssertionError(f"{path} row {i}: argmax disagrees with token {token}")
        if data.read(1):
            raise AssertionError(f"{path}: unexpected trailing logits")
    return digest.digest()


def check_case(case, length, enabled):
    target = PATCH_TOKEN if enabled else BASE_TOKEN
    dump = case / "prefill"
    check_ids(dump / "f0_tokens.i32", length, PROMPT_TOKEN)
    prefill = check_ids(dump / "f0_argmax.i32", length, target)
    teacher = check_ids(case / "decode_tf_argmax.i32", len(DECODE_INPUTS), target)
    check_ids(case / "greedy.i32", 1 + len(DECODE_INPUTS), target)
    return (
        check_logits(dump / "f0_logits.f32", prefill[-KEEP_LOGITS:], enabled),
        check_logits(case / "decode_tf_logits.f32", teacher, enabled),
    )


def run(executable, root, lengths):
    model, adapter, reference = root / "model", root / "adapter", root / "ref"
    create_model(model)
    create_adapter(adapter)
    for length in lengths:
        directory = reference / str(length)
        directory.mkdir(parents=True)
        (directory / "prefill_tokens.i32").write_bytes(struct.pack("<i", PROMPT_TOKEN) * length)
        (directory / "decode_inputs.i32").write_bytes(struct.pack("<2i", *DECODE_INPUTS))

    # Do not inherit a user's model, adapter, debugging or speculative settings.
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LUNAMICA_", "MOMETAL_", "MM_NIGHT_"))}
    clean.update(HOME=str(root), TMPDIR=str(root), MOMETAL_NO_BINARCHIVE="1",
                 MOMETAL_QWEN4_DUMP_LAST=str(KEEP_LOGITS))
    baseline = {}
    for phase in ("off", "on", "restored"):
        enabled = phase == "on"
        env = clean.copy()
        if enabled:
            env["LUNAMICA_OUTPUT_PEFT"] = str(adapter)
        with tempfile.TemporaryDirectory(dir=root, prefix=phase) as output:
            subprocess.run(
                [executable, "--no-pld", model, output, reference, *map(str, lengths)],
                cwd=root, env=env, check=True,
            )
            for length in lengths:
                digest = check_case(Path(output) / str(length), length, enabled)
                if phase == "off":
                    baseline[length] = digest
                if phase == "restored" and digest != baseline[length]:
                    raise AssertionError(f"{length}: logits changed after removing adapter")
                print(f"PASS phase={phase} rows={length} token={PATCH_TOKEN if enabled else BASE_TOKEN}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to the qwen4_e2e test binary")
    parser.add_argument("--long", action="store_true", help="also check 2051 tokens across a prefill chunk boundary")
    args = parser.parse_args()
    lengths = [3, 9, 128]
    if args.long:
        lengths.append(2051)
    executable = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="ht01-mini-") as directory:
        run(executable, Path(directory), lengths)
    print("PASS synthetic HT01 rank-1 adapter: 13 -> 31 -> 13, baseline logits restored")


if __name__ == "__main__":
    main()
