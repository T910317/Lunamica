"""CPU-only check of routed SwiGLU packs. Run python3 -B tests/ht35_pack.py build."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ht01.mini_model import SparseWeights

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build").resolve()
DRIVER = r"""
#import <CoreML/CoreML.h>
#include "ane_builder.hpp"
#include <algorithm>
#include <iostream>

// Exercise Core ML itself with x[0, 0, 0, 0] = 1/16, all other channels zero.
int predict(const char* path) {
    @autoreleasepool {
        NSError* error = nil;
        MLModelConfiguration* config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUOnly;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        MLModel* model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) { NSLog(@"%@", error); return 3; }
        MLMultiArray* x = [[MLMultiArray alloc] initWithShape:@[@1,@128,@1,@256]
            dataType:MLMultiArrayDataTypeFloat16 error:&error];
        if (!x) { NSLog(@"%@", error); return 4; }
        std::fill_n(static_cast<__fp16*>(x.dataPointer), x.count, 0.0f);
        x[0] = @0.0625;
        auto* inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&error];
        id<MLFeatureProvider> result = [model predictionFromFeatures:inputs error:&error];
        MLMultiArray* y = [result featureValueForName:@"y"].multiArrayValue;
        if (![y.shape isEqualToArray:@[@1,@128,@1,@256]]) { NSLog(@"%@", error); return 5; }
        for (int i = 0; i < 128; ++i) std::cout << y[@[@0,@(i),@0,@0]].floatValue << "\n";
        return 0;
    }
}

int main(int argc, char** argv) {
    if (argc == 2) return predict(argv[1]);
    mi::AneLinearBuildOptions opts;
    opts.model_dir = argv[1];
    opts.out_dir = argv[2];
    opts.format = argv[3];
    opts.workers = 2;
    for (int i = 4; i < argc; i += 2)
        opts.packs.push_back(mi::qwen4_ane_routed_pack(std::stoul(argv[i]), std::stoul(argv[i+1])));
    for (const auto& pack : mi::qwen4_ane_linear_packs(opts.model_dir))
        if (pack.routed) return 2;
    std::string why;
    bool before = mi::verify_ane_linear_packs(opts, opts.out_dir, &why);
    auto result = mi::build_ane_linear_packs(opts);
    bool after = mi::verify_ane_linear_packs(opts, opts.out_dir, &why);
    std::cout << before << " " << result.ok << " " << result.built_layers << " "
              << result.cached_layers << " " << after << "\n" << result.error << "\n" << why << "\n";
}
"""


class RoutedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.driver = Path(tmp.name) / "ht35"
        frameworks = "Foundation Metal CoreFoundation CoreGraphics ImageIO CoreML CoreVideo IOSurface"
        subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-mmacosx-version-min=15.0",
                "-flto=thin",
                "-I",
                ROOT / "src/ane",
                "-x",
                "objective-c++",
                "-fobjc-arc",
                "-",
                "-x",
                "none",
                BUILD / "libmometal_runtime.a",
                BUILD / "libmometal_host.a",
                *[a for f in frameworks.split() for a in ("-framework", f)],
                "-o",
                cls.driver,
            ],
            input=DRIVER,
            text=True,
            check=True,
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "model"
        self.model.mkdir()
        self.out = Path(tmp.name) / "packs"
        self.cfg = {
            "model_type": "qwen4_moe",
            "num_hidden_layers": 2,
            "num_experts": 3,
            "hidden_size": 128,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 192,
            "quantization": {"bits": 6, "group_size": 64, "mode": "affine"},
        }
        self.header = {}
        self.payloads = [bytearray(), bytearray()]
        self.expected = {}
        for layer in range(2):
            for proj, (name, rows, cols) in enumerate((("gate", 64, 128), ("up", 64, 128), ("down", 128, 64))):
                stem = f"model.layers.{layer}.mlp.switch_mlp.{name}_proj"
                codes, scales, biases = bytearray(), bytearray(), bytearray()
                for expert in range(3):
                    expected = bytearray()
                    for g in range(rows * cols // 64):
                        # Distinct values in every group. Form FP16 references before packing into U32.
                        seed = 3 * layer + 7 * expert + 13 * proj + g
                        scale = (seed % 23 - 11) / 64
                        bias = (seed % 29 - 14) / 8
                        values = [(i * 37 + seed) % 64 for i in range(64)]
                        expected.extend(struct.pack("<64e", *(v * scale + bias for v in values)))
                        codes.extend(sum(v << (6 * i) for i, v in enumerate(values)).to_bytes(48, "little"))
                        scales.extend(struct.pack("<f", scale)[2:])
                        biases.extend(struct.pack("<f", bias)[2:])
                    self.expected.setdefault((layer, expert), []).append(expected)
                for suffix, data, dtype, width, shard in (
                    ("weight", codes, "U32", cols * 6 // 32, 0),
                    ("scales", scales, "BF16", cols // 64, 1),
                    ("biases", biases, "BF16", cols // 64, 1),
                ):
                    payload = self.payloads[shard]
                    start = len(payload)
                    payload.extend(data)
                    self.header[stem + "." + suffix] = {
                        "dtype": dtype,
                        "shape": [3, rows, width],
                        "data_offsets": [start, len(payload)],
                    }

    def save(self, prefix=""):
        (self.model / "config.json").write_text(json.dumps(self.cfg))
        index = {}
        for shard, payload in enumerate(self.payloads):
            tensors = {prefix + k: v for k, v in self.header.items() if k.endswith(".weight") == (shard == 0)}
            raw = json.dumps(tensors, separators=(",", ":")).encode()
            raw += b" " * ((1 - len(raw)) % 4)  # Deliberately unaligned codes and BF16 parameters.
            name = f"part-{shard}.safetensors"
            (self.model / name).write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
            index.update(dict.fromkeys(tensors, name))
        (self.model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))

    def run_plan(self, plan=((0, 1),), flag="1", fmt="f16"):
        result = subprocess.run(
            [self.driver, self.model, self.out, fmt, *(str(n) for pair in plan for n in pair)],
            env=dict(os.environ, LUNAMICA_MIXED_ANE=flag),
            check=True,
            text=True,
            capture_output=True,
        )
        status, self.error, self.reason = result.stdout.splitlines()
        return tuple(map(int, status.split()))

    def check_bundle(self, layer, expert):
        bundle = self.out / f"L{layer}_e{expert}_f16.mlmodelc"
        data = (bundle / "weights/weight.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<II", data), (3, 2))
        offset = 64
        for expected in self.expected[layer, expert]:
            tag, dtype, size, start = struct.unpack_from("<IIQQ", data, offset)
            self.assertEqual((tag, dtype, size, start), (0xDEADBEEF, 1, len(expected), offset + 64))
            self.assertTrue(data[start : start + size] == expected, (layer, expert, offset))
            offset = (start + size + 63) & ~63
        self.assertEqual(len(data), offset)
        mil = (bundle / "model.mil").read_text()
        self.assertIn("tensor<fp16, [64, 128, 1, 1]> w_gate", mil)
        self.assertIn("tensor<fp16, [128, 64, 1, 1]> w_down", mil)
        self.assertIn("silu(x = g)", mil)

    def test_slices_and_cache(self):
        self.save()
        plan = ((1, 2), (0, 0), (1, 0), (1, 1))
        self.assertEqual(self.run_plan(plan), (0, 1, 4, 0, 1), self.error)
        for pair in plan:
            self.check_bundle(*pair)
        self.assertEqual(self.run_plan(plan), (1, 1, 0, 4, 1))
        # A valid but misplaced bundle must fail verification despite its own checksum.
        a, b = [self.out / f"L1_e{x}_f16.mlmodelc" for x in (0, 1)]
        tmp = self.out / "swap"
        a.rename(tmp)
        b.rename(a)
        tmp.rename(b)
        self.assertEqual(self.run_plan(plan), (0, 1, 2, 2, 1))
        self.assertEqual(self.run_plan(((1, 0),)), (0, 1, 1, 0, 1))
        self.assertEqual(self.run_plan(((1, 1),)), (0, 1, 1, 0, 1))

    def test_prefixed_nested(self):
        quant = self.cfg.pop("quantization")
        self.cfg = {"model_type": "qwen4_moe_text", "text_config": self.cfg, "quantization_config": quant}
        self.save(prefix="language_model.")
        self.assertEqual(self.run_plan(), (0, 1, 1, 0, 1), self.error)
        self.check_bundle(0, 1)

    def test_coreml_cpu_only(self):
        self.save()
        self.assertEqual(self.run_plan(), (0, 1, 1, 0, 1), self.error)
        result = subprocess.check_output([self.driver, self.out / "L0_e1_f16.mlmodelc"], text=True)
        observed = list(map(float, result.splitlines()))
        gate, up, down = (struct.unpack("<8192e", w) for w in self.expected[0, 1])
        act = []
        for i in range(64):
            g, u = gate[128 * i] / 16, up[128 * i] / 16
            act.append((g / (1 + math.exp(-g))) * u)
        expected = [sum(down[i * 64 + j] * act[j] for j in range(64)) for i in range(128)]
        self.assertEqual(len(observed), len(expected))
        rel = math.dist(observed, expected) / math.hypot(*expected)
        print(f"Core ML CPUOnly routed SwiGLU relative L2 error {rel:.8g}")
        self.assertLess(rel, 2e-3)

    def test_native_dimensions_last_expert(self):
        # Like Qwen4Model, use D=2048, I=512, E=256 when optional dimensions are absent.
        weights = SparseWeights()
        for i, (name, out, width) in enumerate((("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512))):
            stem = f"model.layers.39.mlp.switch_mlp.{name}_proj"
            weights.affine(stem, out, width, experts=256)
            groups = out * width // 64
            weights.fill(stem + ".biases", i + 1, 1, first=255 * groups)
            weights.fill(stem + ".biases", -(i + 1), 1, first=256 * groups - 1)
        weights.write(self.model / "model.safetensors")
        cfg = {"model_type": "qwen4_moe", "num_hidden_layers": 40, "quantization": self.cfg["quantization"]}
        (self.model / "config.json").write_text(json.dumps(cfg))
        self.assertEqual(self.run_plan(((39, 255),)), (0, 1, 1, 0, 1), self.error)
        data = (self.out / "L39_e255_f16.mlmodelc/weights/weight.bin").read_bytes()
        self.assertEqual(len(data), 64 + 3 * (64 + 2048 * 512 * 2))
        offset = 64
        for i in (1, 2, 3):
            _, _, size, start = struct.unpack_from("<IIQQ", data, offset)
            self.assertEqual(struct.unpack_from("<e", data, start)[0], i)
            self.assertEqual(struct.unpack_from("<e", data, start + size - 2)[0], -i)
            offset = start + size

    def test_conflicting_module_precision(self):
        key = "model.layers.0.mlp.switch_mlp.up_proj"
        for override in (False, {"bits": 8, "group_size": 64}):
            with self.subTest(override=override):
                self.cfg["quantization"][key] = override
                self.save()
                self.assertEqual(self.run_plan(), (0,) * 5)
                self.assertIn(key, self.error)
                self.assertFalse(self.out.exists())

    def test_only_requested_slice_is_read(self):
        self.payloads[1][:2] = b"\xc0\x7f"  # A NaN scale in expert zero must not spoil expert one.
        self.save()
        self.assertEqual(self.run_plan(), (0, 1, 1, 0, 1), self.error)
        self.check_bundle(0, 1)
        self.assertEqual(self.run_plan(((0, 0),)), (0,) * 5)
        self.assertIn("non-finite", self.error)
        self.assertFalse((self.out / "L0_e0_f16.mlmodelc").exists())

    def test_selection(self):
        self.save()
        for kwargs in (
            {"plan": ((2, 0),)},
            {"plan": ((0, 3),)},
            {"plan": ((0, 4294967295),)},
            {"plan": ((0, 0), (0, 0))},
            {"flag": "0"},
            {"fmt": "i8"},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.run_plan(**kwargs), (0,) * 5)
                self.assertTrue(self.error and self.reason)
                self.assertFalse(self.out.exists())

    def test_layout_and_config(self):
        key = "model.layers.0.mlp.switch_mlp.down_proj"
        w, s, b = (self.header[key + "." + k] for k in ("weight", "scales", "biases"))
        for obj, attr, bad in (
            (w, "shape", [3, 128, 16]),
            (s, "shape", [3, 128, 2]),
            (w, "shape", [3, 128, 12.5]),
            (w, "shape", [128, 12]),
            (b, "dtype", "F16"),
            (s, "data_offsets", [0, 1]),
            (w, "data_offsets", [0, 1]),
            (b, "shape", [2, 128, 1]),
            (self.cfg, "num_experts", 4),
            (self.cfg, "num_hidden_layers", 1.5),
            (self.cfg, "moe_intermediate_size", 128),
            (self.cfg, "hidden_size", 64),
            (self.cfg["quantization"], "group_size", 32),
            (self.cfg["quantization"], "bits", 4),
        ):
            with self.subTest(attr=attr, bad=bad):
                old, obj[attr] = obj[attr], bad
                self.save()
                self.assertEqual(self.run_plan(), (0,) * 5)
                self.assertTrue(self.error and self.reason)
                self.assertFalse(self.out.exists())
                obj[attr] = old
        del self.header[key + ".biases"]
        self.save()
        self.assertEqual(self.run_plan(), (0,) * 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
