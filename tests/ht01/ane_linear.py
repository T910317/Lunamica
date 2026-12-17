"""CPU-only ANE pack regression. Run python3 -B tests/ht01/ane_linear.py build after check-lunamica.sh."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build").resolve()
DRIVER = r"""
#include "ane_builder.hpp"
#include <iostream>
int main(int, char** argv) {
    mi::AneLinearBuildOptions o;
    o.model_dir = argv[1];
    o.out_dir = argv[2];
    o.format = argv[3];
    o.workers = 2;
    o.packs = mi::qwen4_ane_linear_packs(o.model_dir);
    if (std::string(argv[4]) == "only-in") o.packs.resize(1);
    if (std::string(argv[4]) == "routed") o.packs[0].tensors = {"model.layers.0.mlp.switch_mlp.gate_proj"};
    const auto bytes = mi::qwen4_ane_linear_pack_bytes(o.model_dir, o.format);
    std::string why;
    bool verify = mi::verify_ane_linear_packs(o, o.out_dir, &why);
    mi::AneBuildResult result;
    if (std::string(argv[4]) != "verify") result = mi::build_ane_linear_packs(o);
    const bool after = mi::verify_ane_linear_packs(o, o.out_dir, &why);
    std::cout << bytes << " " << verify << " " << result.ok << " " << result.built_layers << " "
              << result.cached_layers << " " << after << "\n" << result.error << "\n" << why << "\n"
              << mi::default_ane_linear_dir(o.model_dir, o.format, o.rows) << "\n";
}
"""


class LinearTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.driver = Path(tmp.name) / "ane-test"
        frameworks = "Foundation Metal CoreFoundation CoreGraphics ImageIO CoreML CoreVideo IOSurface"
        subprocess.run([
            "clang++", "-std=c++20", "-mmacosx-version-min=15.0", "-flto=thin", "-I", ROOT / "src/ane",
            "-x", "c++", "-", "-x", "none", BUILD / "libmometal_runtime.a", BUILD / "libmometal_host.a",
            *[a for f in frameworks.split() for a in ("-framework", f)], "-o", cls.driver,
        ], input=DRIVER, text=True, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.model = self.path / "model"
        self.model.mkdir()

    def make(self, bits=8, layers=2, broken="", shared=True):
        cfg = {"model_type": "qwen4_moe", "num_hidden_layers": layers,
               "hidden_size": 128, "shared_expert_intermediate_size": 64,
               "layer_types": ["indexed_attention" if (i + 1) % min(4, layers) == 0 and layers > 1
                               else "linear_attention" for i in range(layers)],
               "quantization": {"bits": 4 if bits == 4 else 6, "group_size": 64, "mode": "affine"}}
        if broken == "g32":
            cfg["quantization"]["group_size"] = 32
        if broken == "hidden":
            cfg["hidden_size"] = 256
        if broken == "middle":
            cfg["shared_expert_intermediate_size"] = 128
        if broken == "schema":
            cfg["quantization"]["mode"] = "mxfp4"
        (self.model / "config.json").write_text(json.dumps(cfg))
        headers = [{}, {}]
        payloads = [bytearray(), bytearray()]
        self.blobs = {}

        def put(name, shape, dtype, data, shard=0):
            payload = payloads[shard]
            start = len(payload)
            payload.extend(data)
            headers[shard][name] = dict(shape=shape, dtype=dtype, data_offsets=[start, len(payload)])

        def matrix(name, rows, cols):
            # Produce a scalar reference before packing. Every group has separate signed BF16 parameters.
            b = bits
            seed = sum(name.encode())
            packed, scales, biases, expected = [bytearray() for _ in range(4)]
            for g in range(rows * cols // 64):
                scale = (-1 if g % 2 else 1) * (129 + g % 97) / 8192 if g % 9 else 0
                bias = ((g % 9) - 4) / 8
                scales.extend(struct.pack("<f", scale)[2:])
                biases.extend(struct.pack("<f", bias)[2:])
                codes = [(i * 37 + g * 53 + seed) % (1 << b) for i in range(64)]
                word = sum(q << (b * j) for j, q in enumerate(codes))
                packed.extend(word.to_bytes(b * 8, "little"))
                expected.extend(struct.pack("<64e", *(q * scale + bias for q in codes)))
            put(name + ".weight", [rows, cols * b // 32], "U32", packed)
            put(name + ".scales", [rows, cols // 64], "BF16", scales, 1)
            put(name + ".biases", [rows, cols // 64], "BF16", biases, 1)
            return bytes(expected)

        for i, layer in enumerate(cfg["layer_types"]):
            base = f"model.layers.{i}."
            gdn = layer == "linear_attention"
            prefix = base + ("linear_attn." if gdn else "self_attn.")
            names = ("in_proj_qkv", "in_proj_z") if gdn else ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
            self.blobs[f"L{i}_in"] = [b"".join(matrix(prefix + n, 4, 128) for n in names)]
            width = 4096 if layers == 2 else 64
            out = matrix(prefix + ("out_proj" if gdn else "o_proj"), 128, width)
            self.blobs[f"L{i}_out"] = [out]
            if width == 4096:
                self.blobs[f"L{i}_out"] = [b"".join(out[j + k:j + k + 4096] for j in range(0, len(out), 8192))
                                            for k in (0, 4096)]
            if shared:
                stem = base + "mlp.shared_expert."
                self.blobs[f"L{i}_sh"] = [matrix(stem + n, r, c) for n, r, c in
                                         (("gate_proj", 64, 128), ("up_proj", 64, 128), ("down_proj", 128, 64))]
        # The routed experts have an extra leading axis. They must never enter a dense ANE pack.
        routed = "model.layers.0.mlp.switch_mlp.gate_proj"
        put(routed + ".weight", [2, 4, 24], "U32", bytes(2 * 4 * 24 * 4))
        for suffix in (".scales", ".biases"):
            put(routed + suffix, [2, 4, 2], "BF16", bytes(2 * 4 * 2 * 2), 1)
        key = "model.layers.0.linear_attn.in_proj_qkv"
        if broken == "dtype":
            headers[1][key + ".scales"]["dtype"] = "F16"
        if broken == "missing":
            del headers[1][key + ".biases"]
        if broken == "extra":
            headers[1][key + ".biases"]["data_offsets"][1] += 2
        if broken == "short":
            headers[0][key + ".weight"]["data_offsets"][1] -= 4
        if broken == "shape":
            headers[1][key + ".biases"]["shape"][1] += 1
        if broken == "fraction":
            headers[0][key + ".weight"]["shape"][1] += 0.5
        if broken == "offset":
            headers[1][key + ".scales"]["data_offsets"][0] += 0.5
        if broken == "words":
            headers[0][key + ".weight"]["shape"][1] -= 1
        if broken == "overflow":
            payloads[1][:2] = struct.pack("<f", 65536.0)[2:]
        if broken == "nan":
            payloads[1][:2] = b"\xc0\x7f"
        index = {}
        for i, h in enumerate(headers):
            header = json.dumps(h, separators=(",", ":")).encode()
            header += b" " * ((1 + 2 * i - len(header)) % 4)  # Exercise odd data addresses on both shards.
            f = f"part-{i}.safetensors"
            (self.model / f).write_bytes(struct.pack("<Q", len(header)) + header + payloads[i])
            index.update(dict.fromkeys(h, f))
        (self.model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        return sum(len(b) for group in self.blobs.values() for b in group)

    def run_driver(self, flag="1", fmt="f16", action="all"):
        env = os.environ.copy()
        env.pop("LUNAMICA_MIXED_ANE", None)
        if flag is not None:
            env["LUNAMICA_MIXED_ANE"] = flag
        self.out = self.path / fmt
        result = subprocess.run([self.driver, self.model, self.out, fmt, action], env=env,
                                check=True, capture_output=True, text=True)
        values, self.err, self.reason, self.cache = result.stdout.splitlines()
        return tuple(map(int, values.split()))

    def compare(self):
        for name, expected in self.blobs.items():
            bundle = self.out / (name + "_f16.mlmodelc")
            data = (bundle / "weights/weight.bin").read_bytes()
            self.assertEqual(struct.unpack_from("<II", data), (len(expected), 2), name)
            offset = 64
            for blob in expected:
                tag, dt, size, start = struct.unpack_from("<IIQQ", data, offset)
                self.assertEqual((tag, dt, size, start), (0xDEADBEEF, 1, len(blob), offset + 64), name)
                self.assertTrue(data[start:start + size] == blob, name)
                offset = (start + size + 63) & ~63
            self.assertEqual(len(data), offset)

    def test_no_silent_q4_reinterpretation(self):
        expected = self.make(layers=1, shared=False)
        observed = self.run_driver(flag=None)
        self.assertEqual(observed, (0,) * 6, f"Q8 packed with opt-in off, correct f16 bytes={expected}")

    def test_legacy(self):
        expected = self.make(bits=4)
        self.assertEqual(self.run_driver(flag=None), (expected, 0, 1, 6, 0, 1))
        self.compare()
        self.assertIn("-lin-f16-r256", self.cache)
        self.assertEqual(self.run_driver(), (expected, 1, 1, 0, 6, 1))
        self.assertEqual(self.run_driver(fmt="i8")[1:], (0, 1, 6, 0, 1))

    def test_mixed(self):
        expected = self.make()
        self.assertEqual(self.run_driver(), (expected, 0, 1, 6, 0, 1), self.err)
        self.compare()
        self.assertNotIn("-lin-f16-r256", self.cache)
        self.assertEqual(self.run_driver(), (expected, 1, 1, 0, 6, 1))
        for flag in (None, "0", "true", "11"):
            self.assertEqual(self.run_driver(flag=flag), (0,) * 6)
        self.assertEqual(self.run_driver(fmt="i8"), (0,) * 6)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.run_driver(action="routed")[1:], (0,) * 5)
        self.assertEqual(self.run_driver(action="only-in")[1:], (0, 1, 1, 0, 1))
        self.assertEqual(self.run_driver(action="verify")[-1], 0)

    def test_cache_isolation(self):
        expected = self.make(layers=1)
        config = self.model / "config.json"
        cfg = json.loads(config.read_text())
        quant = cfg.pop("quantization")
        config.write_text(json.dumps({"model_type": "qwen4_moe_text", "text_config": cfg,
                                      "quantization_config": quant}))
        self.assertEqual(self.run_driver(), (expected, 0, 1, 3, 0, 1))
        meta = self.out / ".ane_linear_meta_f16"
        key = "v=3|kind=linear|input=ht01-q8-g64"
        self.assertTrue(meta.read_text().startswith(key))
        meta.write_text(meta.read_text().replace(key, "v=1|kind=linear"))
        self.assertEqual(self.run_driver(), (expected, 0, 1, 3, 0, 1))
        weight = self.out / "L0_sh_f16.mlmodelc/weights/weight.bin"
        data = bytearray(weight.read_bytes())
        data[157] ^= 0x01
        weight.write_bytes(data)
        self.assertEqual(self.run_driver(), (expected, 0, 1, 1, 2, 1))
        self.compare()

    def test_swapped_whole_layers_are_not_accepted(self):
        expected = self.make()
        self.assertEqual(self.run_driver(), (expected, 0, 1, 6, 0, 1), self.err)
        a, b = [self.out / f"L{i}_out_f16.mlmodelc" for i in (0, 1)]
        self.assertNotEqual((a / "mometal.sum").read_bytes(), (b / "mometal.sum").read_bytes())
        temp = self.out / "tmp"
        a.rename(temp)
        b.rename(a)
        temp.rename(b)
        # Each bundle has its own valid checksum. Its position in the plan is wrong.
        self.assertEqual(self.run_driver(action="verify")[-1], 0)
        self.assertEqual(self.run_driver(), (expected, 0, 1, 2, 4, 1), self.err)
        self.compare()
        self.assertEqual(self.run_driver(), (expected, 1, 1, 0, 6, 1))

    def test_40_layers(self):
        expected = self.make(layers=40)
        self.assertEqual(self.run_driver(), (expected, 0, 1, 120, 0, 1), self.err)
        self.compare()

    def test_invalid_layout(self):
        invalid = ("dtype", "missing", "extra", "short", "shape", "g32", "hidden", "middle",
                   "schema", "words", "fraction", "offset")
        for bits, broken in [(6, ""), *((8, x) for x in invalid)]:
            with self.subTest(bits=bits, broken=broken):
                self.make(bits=bits, layers=1, broken=broken, shared=broken == "middle")
                self.assertEqual(self.run_driver(), (0,) * 6)
                self.assertTrue(self.err and self.reason)
                self.assertFalse(self.out.exists())

    def test_nonfinite(self):
        for bad in ("nan", "overflow"):
            with self.subTest(bad=bad):
                self.make(layers=1, broken=bad, shared=False)
                self.assertEqual(self.run_driver(action="only-in")[1:], (0,) * 5)
                self.assertFalse((self.out / ".ane_linear_meta_f16").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
