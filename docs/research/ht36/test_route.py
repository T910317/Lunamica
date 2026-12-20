"""Offline checks, no model downloads, hardware, or external packages."""
import io
import json
from pathlib import Path
import tempfile
import unittest

import route
from verify import consistent
from reference import input_ids
from documents import document_case


class TestInspection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = dict(model_type="qwen3_5", quantization=dict(bits=4, group_size=64),
                        text_config=dict(hidden_size=64, intermediate_size=2,
                                         linear_num_value_heads=16, linear_value_head_dim=128,
                                         num_hidden_layers=1, full_attention_interval=4))
        self.tensors = {
            "layers.0.mlp.gate_proj.weight": dict(dtype="U32", shape=[2, 8], data_offsets=[0, 64]),
            "layers.0.mlp.gate_proj.scales": dict(dtype="BF16", shape=[2, 1], data_offsets=[64, 68]),
            "layers.0.linear_attn.A_log": dict(dtype="F32", shape=[16], data_offsets=[68, 132])
        }
        (self.folder / "tokenizer.json").write_text("{}")
        self.blob = self.folder / "model.safetensors"

    def inspect(self, tensors=None):
        (self.folder / "config.json").write_text(json.dumps(self.cfg))
        header = json.dumps(self.tensors if tensors is None else tensors).encode()
        self.blob.write_bytes(len(header).to_bytes(8, "little") + header + bytes(132))
        result = route.inspect_local(self.folder)
        self.assertFalse(result["automatic"])
        return result

    def test_triage(self):
        self.assertEqual(self.inspect()["family"], "dense")
        self.cfg["model_type"] = "lfm2"
        self.assertEqual(self.inspect()["family"], "mlx_only")
        self.cfg["model_type"] = "quartz"
        self.assertEqual(self.inspect()["family"], "unknown")

    def test_alog_type(self):
        self.assertEqual(self.inspect()["alog_format"], ["F32"])
        self.assertIn("F32", self.inspect()["next_step"])
        self.tensors["layers.0.linear_attn.A_log"]["shape"] = [8, 2]
        with self.assertRaises(ValueError):
            self.inspect()

    def test_layout(self):
        self.cfg["text_config"]["hidden_size"] = 128
        with self.assertRaises(ValueError):
            self.inspect()
        self.cfg["quantization"]["bits"] = 6
        self.assertIn("unverified", self.inspect()["next_step"])

    def test_damaged_shard(self):
        name = "layers.0.mlp.gate_proj.scales"
        for offsets in ([60, 64], [64, 69], [64, 67]):
            self.tensors[name]["data_offsets"] = offsets
            with self.assertRaises(ValueError):
                self.inspect()

    def test_shard_index(self):
        path = self.folder / "model.safetensors.index.json"
        path.write_text(json.dumps({"weight_map": {"wrong": self.blob.name}}))
        with self.assertRaises(ValueError):
            self.inspect()

    def test_tokenizer_stop_disagreement(self):
        self.cfg["text_config"]["eos_token_id"] = 4
        (self.folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}))
        special = {"id": 6, "special": True, "content": "<|im_end|>"}
        (self.folder / "tokenizer.json").write_text(json.dumps({"added_tokens": [special]}))
        self.assertEqual(self.inspect()["terminator"], "missing in model stop IDs")
        self.cfg["eos_token_id"] = [4, 6]
        self.assertEqual(self.inspect()["terminator"], "listed")
        special["special"] = False
        (self.folder / "tokenizer.json").write_text(json.dumps({"added_tokens": [special]}))
        self.assertEqual(self.inspect()["terminator"], "check manually")

    def test_coverage(self):
        self.assertTrue(route.split_k_risk(9216, 4096))
        self.assertFalse(route.split_k_risk(3584, 2048))
        self.assertFalse(route.split_k_risk(6144, 6144))
        self.assertTrue(route.split_k_risk(6144, 6143))


class TestInputs(unittest.TestCase):
    def test_prompt_bounds(self):
        self.assertEqual(input_ids(io.StringIO("[0,2]"), 2), [0, 2])
        for data in ("[]", "[false]", "[-1]", "[2.1]", "[0,1,2]", "{}"):
            with self.assertRaises(ValueError):
                input_ids(io.StringIO(data), 2)

    def test_only_the_document_has_a_marker(self):
        b, raw, key, offset = document_case(9851, 530, 0, 0)
        plain, text, gold, count = document_case(9851, 530, 0, 0, False)
        self.assertEqual((raw, key, offset), (text, gold, count))
        parts = b["messages"][0]["content"]
        self.assertIn("cache_control", parts[0])
        self.assertNotIn("cache_control", parts[1])
        self.assertNotIn("cache_control", b["messages"][0])
        self.assertEqual(plain["messages"][0]["content"], "".join(v["text"] for v in parts))
        self.assertEqual(raw.encode()[:offset].decode(), parts[0]["text"])


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.data = {("example", 512, i): dict(gpu_ms=110, hf4_ms=85, dispatched_rows=512)
                     for i in range(3)}

    def test_use_uncached_length(self):
        r = route.replay(self.data, "example", 8192, 7680)
        self.assertTrue(r["timing_candidate"])
        self.assertEqual(r["advice"], "stay")
        self.assertFalse(r["automatic"])
        for n, hit, phase in [(8192, 0, "prefill"), (512, 1, "prefill"),
                              (512, 512, "prefill"), (512, 0, "decode")]:
            self.assertEqual(route.replay(self.data, "example", n, hit, phase)["advice"], "stay")
        self.assertEqual(route.replay(self.data, "other", 512)["advice"], "stay")
        with self.assertRaises(ValueError):
            route.replay(self.data, "example", 512, 513)

    def test_advisory_only_after_checks(self):
        self.assertEqual(route.replay(self.data, "example", 512)["advice"], "stay")
        suggestion = route.replay(self.data, "example", 512, guard=[])
        self.assertEqual(suggestion["advice"], "test_coreml")
        self.assertFalse(suggestion["automatic"])
        self.assertEqual(route.replay(self.data, "example", 1024, 512, guard=[])["advice"], "stay")

    def test_published_controls(self):
        data = route.pairs(route.HERE / "pairs.csv")
        for model in ("0.8B", "4B"):
            evidence = route.historical_guard(model)
            self.assertIn("unsupported API option", evidence)
            result = route.replay(data, model, 8192, guard=evidence)
            self.assertTrue(result["timing_candidate"])
            self.assertEqual(result["advice"], "stay")
        self.assertIn("lost case dict", route.historical_guard("4B"))

    def test_quality_precedes_placement(self):
        long = [dict(model="example", seed="1", mode=m, cold_ok=x, follow_ok="1")
                for m, x in (("gpu", "1"), ("hf4", "0"), ("mlx", "1"))]
        qa = [dict(model="example", variant="orig", mode=m, sample=x, tool="http400")
              for m, x in (("gpu", "1"), ("hf4", "0"))]
        guards = route.blockers(long, qa, "example")
        self.assertEqual(len(guards), 3)
        result = route.replay(self.data, "example", 512, guard=guards)
        self.assertTrue(result["timing_candidate"])
        self.assertFalse(result["automatic"])
        self.assertEqual(result["advice"], "stay")
        self.assertTrue(route.blockers([], [], "unseen"))

    def test_negative_controls(self):
        for change in [dict(dispatched_rows=0), dict(hf4_ms=120)]:
            data = self.data.copy()
            key = next(iter(data))
            data[key] = {**data[key], **change}
            self.assertEqual(route.replay(data, "example", 512)["advice"], "stay")
        for row in self.data.values():
            row["hf4_ms"] = 105
        self.assertEqual(route.replay(self.data, "example", 512)["advice"], "stay")
        self.data.popitem()
        self.assertEqual(route.replay(self.data, "example", 512)["advice"], "stay")

    def test_display_rounding(self):
        self.assertTrue(consistent(8192, 4984.9, 1643.4))
        self.assertFalse(consistent(8192, 4984.0, 1643.4))
        self.assertFalse(consistent(128, 20.6, 7000))
        self.assertFalse(consistent(128, 20.6, float("inf")))

    def test_reject_bad_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.csv"
            header = "model,tokens,round,gpu_ms,hf4_ms,dispatched_rows\n"
            row = "X,128,0,1,1,0\n"
            for lines in (row + row, "X,128,0,nan,1,0\n", "X,128,0,1,0,0\n",
                          "X,128,0,1,1,-1\n", "X,-1,0,1,1,0\n"):
                path.write_text(header + lines)
                with self.assertRaises(ValueError):
                    route.pairs(path)


if __name__ == "__main__":
    unittest.main()
