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
#include <stdexcept>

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
        std::cout.precision(12);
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
    for (int i = 4; i < argc; i += 4) {
        const unsigned l = std::stoul(argv[i]), e = std::stoul(argv[i+1]);
        const std::string gain = argv[i+2], graph = argv[i+3];
        try {
            auto p = gain == "default" ? mi::qwen4_ane_routed_pack(l, e)
                : graph == "default" ? mi::qwen4_ane_routed_pack(l, e, std::stoul(gain))
                : mi::qwen4_ane_routed_pack(l, e, std::stoul(gain), graph == "True");
            if (graph == "mutate") p.routed->explicit_sigmoid = true;
            if (gain == "3mutate") p.routed->gain_exponent = 5;
            if (gain == "3bad") p.routed->gain_exponent = 2;
            opts.packs.push_back(std::move(p));
        } catch (const std::invalid_argument& error) {
            std::cout << "0 0 0 0 0\n" << error.what() << "\ninvalid argument\n";
            return 0;
        }
    }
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
        selections = [(*entry, *(("default",) * (4 - len(entry)))) for entry in plan]
        result = subprocess.run(
            [self.driver, self.model, self.out, fmt, *(str(n) for entry in selections for n in entry)],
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
        plan = tuple((0, 1, exp, sg) for exp in (0, 3, 5, 7) for sg in (False, True))
        self.assertEqual(self.run_plan(plan), (0, 1, len(plan), 0, 1), self.error)
        gate, up, down = (struct.unpack("<8192e", w) for w in self.expected[0, 1])
        act = []
        for i in range(64):
            g, u = gate[128 * i] / 16, up[128 * i] / 16
            act.append((g / (1 + math.exp(-g))) * u)
        expected = [sum(down[i * 64 + j] * act[j] for j in range(64)) for i in range(128)]
        for _, _, exponent, sg in plan:
            suffix = (f"_x{exponent}" if exponent else "") + ("_sg" if sg else "")
            result = subprocess.check_output([self.driver, self.out / f"L0_e1{suffix}_f16.mlmodelc"], text=True)
            observed = [math.ldexp(float(line), -exponent) for line in result.splitlines()]
            self.assertEqual(len(observed), len(expected))
            rel = math.dist(observed, expected) / math.hypot(*expected)
            print(f"Core ML CPUOnly routed SwiGLU gain 2^{exponent} explicit sigmoid {sg} relative L2 error {rel:.8g}")
            self.assertLess(rel, 2e-3)

    def test_explicit_sigmoid_graph_and_cache(self):
        self.save()
        plan = ((0, 1), (0, 1, 0, True), (0, 1, 3), (0, 1, 3, True))
        self.assertEqual(self.run_plan(plan), (0, 1, 4, 0, 1), self.error)
        meta = self.out / ".ane_linear_meta_f16"
        self.assertTrue(meta.read_bytes().startswith(b"v=6|kind=linear|input=ht35-routed-g64-sigmoid|"))
        for suffix in ("", "_x3"):
            normal = self.out / f"L0_e1{suffix}_f16.mlmodelc"
            explicit = self.out / f"L0_e1{suffix}_sg_f16.mlmodelc"
            for file in ("weights/weight.bin", "coremldata.bin"):
                self.assertTrue((normal / file).read_bytes() == (explicit / file).read_bytes(), file)
            self.assertIn("silu(x = g)", (normal / "model.mil").read_text())
            mil = (explicit / "model.mil").read_text()
            self.assertNotIn("silu(", mil)
            self.assertIn("sg = sigmoid(x = g)", mil)
            self.assertIn("s = mul(x = g, y = sg)", mil)
            self.assertIn("act = mul(x = s, y = u)", mil)
        self.assertEqual(self.run_plan(plan), (1, 1, 0, 4, 1))
        tmp = self.out / "swap"
        normal.rename(tmp)
        explicit.rename(normal)
        tmp.rename(explicit)
        self.assertEqual(self.run_plan(plan), (0, 1, 2, 2, 1))
        self.assertEqual(self.run_plan(((0, 1, 0, True),)), (0, 1, 1, 0, 1))
        self.assertEqual(self.run_plan(((0, 1, 0, "mutate"),)), (0,) * 5)
        self.assertIn("inconsistent routed pack", self.error)
        self.assertEqual(self.run_plan(((0, 1, 0, True),), fmt="i8"), (0,) * 5)
        self.assertEqual(self.run_plan(((0, 1, 0, True),), flag="0"), (0,) * 5)
        self.assertEqual(self.run_plan(((0, 1, 2, True),)), (0,) * 5)
        self.assertEqual(self.run_plan(((0, 1, 0, False),)), (0, 1, 1, 0, 1))
        self.assertEqual(self.run_plan(), (1, 1, 0, 1, 1))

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

    def test_up_gain_precedes_fp16_rounding(self):
        # Alter two BF16 groups of layer 0, expert 1, using full BF16 mantissas.
        # The tiny group distinguishes round16(W * gain) from round16(W) * gain.
        key = "model.layers.0.mlp.switch_mlp.up_proj"
        gate, original_up, down = self.expected[0, 1]
        up = list(struct.unpack("<8192e", original_up))
        for g, (scale, bias) in enumerate(((129 / 8192, -0.5), (-131 / 2**34, 199 / 2**32))):
            for suffix, value in (("scales", scale), ("biases", bias)):
                pos = self.header[f"{key}.{suffix}"]["data_offsets"][0] + (128 + g) * 2
                self.payloads[1][pos : pos + 2] = struct.pack("<f", value)[2:]
            up[g * 64 : g * 64 + 64] = [((37 * i + 20 + g) % 64) * scale + bias for i in range(64)]
        self.save()
        source = {f: f.read_bytes() for f in self.model.iterdir()}
        plan = tuple((0, 1, exponent) for exponent in (0, 3, 5, 7))
        self.assertEqual(self.run_plan(plan), (0, 1, 4, 0, 1), self.error)
        for _, _, exponent in plan:
            suffix = f"_x{exponent}" if exponent else ""
            path = self.out / f"L0_e1{suffix}_f16.mlmodelc/weights/weight.bin"
            data = path.read_bytes()
            offset = 64
            expected_up = struct.pack("<8192e", *(v * 2**exponent for v in up))
            for expected in (gate, expected_up, down):
                tag, dtype, size, start = struct.unpack_from("<IIQQ", data, offset)
                self.assertEqual((tag, dtype, size, start), (0xDEADBEEF, 1, len(expected), offset + 64))
                self.assertTrue(data[start : start + size] == expected, (exponent, offset))
                offset = start + size
            self.assertEqual(len(data), offset)
        self.assertEqual(self.run_plan(plan), (1, 1, 0, 4, 1))
        for f, raw in source.items():
            self.assertTrue(f.read_bytes() == raw, f)
        a, b = [self.out / f"L0_e1_x{x}_f16.mlmodelc" for x in (3, 7)]
        tmp = self.out / "swap"
        a.rename(tmp)
        b.rename(a)
        tmp.rename(b)
        self.assertEqual(self.run_plan(plan), (0, 1, 2, 2, 1))

    def test_gain_metadata_and_invalid_exponents(self):
        self.save()
        self.assertEqual(self.run_plan(), (0, 1, 1, 0, 1))
        meta = self.out / ".ane_linear_meta_f16"
        original = meta.read_bytes()
        self.assertTrue(original.startswith(b"v=4|kind=linear|input=ht35-routed-g64|"))
        self.assertEqual(self.run_plan(((0, 1, 0),)), (1, 1, 0, 1, 1))
        self.assertEqual(original, meta.read_bytes())
        for bad in (1, 2, 4, 6, 8, 32, 4294967295):
            self.assertEqual(self.run_plan(((0, 1, bad),)), (0,) * 5)
            self.assertEqual(self.reason, "invalid argument")
            self.assertIn("gain", self.error)
        self.assertEqual(self.run_plan(((0, 1, 3),)), (0, 1, 1, 0, 1))
        scaled = meta.read_bytes()
        self.assertTrue(scaled.startswith(b"v=5|kind=linear|input=ht35-routed-g64-up-gain|"))
        self.assertNotEqual(original, scaled)
        for bad in ("3mutate", "3bad"):
            self.assertEqual(self.run_plan(((0, 1, bad),)), (0,) * 5)
            self.assertTrue(self.error and self.reason)
            self.assertEqual(scaled, meta.read_bytes())
        self.assertEqual(self.run_plan(((0, 1, 5),)), (0, 1, 1, 0, 1))
        self.assertNotEqual(scaled, meta.read_bytes())
        self.assertEqual(self.run_plan(((0, 1, 5),), fmt="i8"), (0,) * 5)
        self.header["model.layers.0.mlp.switch_mlp.up_proj.biases"]["dtype"] = "F16"
        self.save()
        self.assertEqual(self.run_plan(((0, 1, 5),)), (0,) * 5)
        self.assertIn("BF16", self.error)

    def test_gain_overflow(self):
        key = "model.layers.0.mlp.switch_mlp.up_proj.biases"
        pos = self.header[key]["data_offsets"][0] + 128 * 2
        self.payloads[1][pos : pos + 2] = struct.pack("<f", 1024.0)[2:]
        self.save()
        self.assertEqual(self.run_plan(((0, 1, 7),)), (0,) * 5)
        self.assertIn("non-finite", self.error)
        self.assertFalse((self.out / "L0_e1_x7_f16.mlmodelc").exists())
        self.assertFalse((self.out / ".ane_linear_meta_f16").exists())
        self.assertEqual(self.run_plan(), (0, 1, 1, 0, 1))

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
