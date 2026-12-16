"""Synthetic safetensors headers only. No weights are downloaded or read."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import quant_audit

L = "model.layers.0"


def packed(prefix, out, inputs, bits, group=64, experts=None, scale="BF16"):
    lead = [experts, out] if experts else [out]
    return {
        prefix + ".weight": ("U32", lead + [inputs * bits // 32]),
        prefix + ".scales": (scale, lead + [inputs // group]),
        prefix + ".biases": (scale, lead + [inputs // group]),
    }


def raw_header(directory, header, size, name="model.safetensors"):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    with Path(directory, name).open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(f.tell() + size)  # sparse synthetic payload, never read


def write(directory, tensors, quantization):
    header = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for k, (dtype, shape) in tensors.items():
        end = offset + math.prod(shape) * (4 if dtype in {"F32", "U32"} else 2)
        header[k] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw_header(directory, header, offset)
    Path(directory, "config.json").write_text(json.dumps(dict(quantization=quantization)))


def mixed():
    """Routed experts 6-bit, shared expert and head 8-bit, one BF16 projection."""
    t = {}
    t.update(packed(f"{L}.mlp.switch_mlp.up_proj", 512, 1024, 6, experts=8))
    t.update(packed(f"{L}.mlp.shared_expert.up_proj", 512, 1024, 8))
    t.update(packed(f"{L}.self_attn.q_proj", 1024, 1024, 4))
    t.update(packed("lm_head", 4096, 1024, 8))
    t[f"{L}.linear_attn.in_proj_a.weight"] = ("BF16", [16, 1024])
    q = {
        "group_size": 64,
        "bits": 4,
        f"{L}.mlp.switch_mlp.up_proj": {"group_size": 64, "bits": 6},
        f"{L}.mlp.shared_expert.up_proj": {"group_size": 64, "bits": 8},
        "lm_head": {"group_size": 64, "bits": 8},
        f"{L}.linear_attn.in_proj_a": False,
    }
    return t, q


class QuantAuditTest(unittest.TestCase):
    def run_audit(self, tensors, quantization):
        with tempfile.TemporaryDirectory() as d:
            write(d, tensors, quantization)
            return quant_audit.audit(d)

    def test_reads_per_tensor_precision(self):
        r = self.run_audit(*mixed())
        self.assertEqual(r["errors"], [])
        self.assertEqual(r["precision_mix"], {"4-bit g64": 1, "6-bit g64": 1, "8-bit g64": 2, "BF16": 1})
        rows = {x["name"]: x for x in r["tensors"]}
        experts = rows[f"{L}.mlp.switch_mlp.up_proj"]
        self.assertEqual(experts["logical_shape"], [8, 512, 1024])
        self.assertTrue(experts["crosses_word"])
        self.assertFalse(rows["lm_head"]["crosses_word"])

    def test_refuses_instead_of_requantizing(self):
        r = self.run_audit(*mixed())
        self.assertFalse(r["loadable_without_precision_loss"])
        blocked = {x["name"] for x in r["blocked"]}
        # Even a dense BF16 in_proj_a cannot enter this profile's load_q4w.
        self.assertEqual(blocked, {f"{L}.mlp.switch_mlp.up_proj", f"{L}.mlp.shared_expert.up_proj",
                                   f"{L}.linear_attn.in_proj_a", "lm_head"})

    def test_plain_q4_passes(self):
        t = packed(f"{L}.self_attn.q_proj", 1024, 1024, 4)
        t.update(packed(f"{L}.mlp.gate", 8, 1024, 8))
        q = {"group_size": 64, "bits": 4, f"{L}.mlp.gate": {"group_size": 64, "bits": 8}}
        r = self.run_audit(t, q)
        self.assertTrue(r["loadable_without_precision_loss"], r)

    def test_shared_gate_repack_is_flagged(self):
        t = packed(f"{L}.mlp.shared_expert_gate", 1, 1024, 8)
        r = self.run_audit(t, {"group_size": 64, "bits": 8})
        self.assertEqual(r["blocked"][0]["status"], "requantized")

    def test_missing_biases(self):
        t = packed(f"{L}.self_attn.q_proj", 64, 128, 4)
        del t[f"{L}.self_attn.q_proj.biases"]
        r = self.run_audit(t, {"group_size": 64, "bits": 4})
        self.assertIn("without biases", r["errors"][0])

    def test_width_mismatch_names_key_and_shape(self):
        t = packed(f"{L}.self_attn.q_proj", 64, 128, 6)
        r = self.run_audit(t, {"group_size": 64, "bits": 4})
        self.assertIn(f"{L}.self_attn.q_proj", r["errors"][0])
        self.assertIn("24 words", r["errors"][0])

    def test_unsupported_group_and_mode(self):
        t = packed(f"{L}.self_attn.q_proj", 64, 256, 4, group=32)
        r = self.run_audit(t, {"group_size": 32, "bits": 4})
        self.assertEqual(r["blocked"][0]["status"], "unsupported")
        r = self.run_audit(t, {"group_size": 32, "bits": 4, "mode": "mxfp4"})
        self.assertIn("mode mxfp4", r["errors"][0])

    def test_stray_override_and_orphan_scales(self):
        t = packed(f"{L}.self_attn.q_proj", 64, 128, 4)
        t["orphan.scales"] = ("BF16", [64, 2])
        r = self.run_audit(t, {"group_size": 64, "bits": 4, "ghost.proj": {"bits": 8, "group_size": 64}})
        self.assertIn("orphan.scales: no matching .weight", r["errors"])
        self.assertIn("config.json override ghost.proj matches no tensor", r["errors"])

    def test_empty_inventory_never_certifies_a_model(self):
        for tensors in ({}, {"x": ("BF16", [1])}):
            with self.subTest(tensors=tensors):
                r = self.run_audit(tensors, {})
                self.assertFalse(r["loadable_without_precision_loss"])
                self.assertTrue(r["errors"])

    def test_shapes_and_offsets(self):
        for shape in ([0], [-1], [True], [1.0], "1", []):
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as d:
                raw_header(d, {"m.weight": dict(dtype="BF16", shape=shape, data_offsets=[0, 2])}, 2)
                with self.assertRaisesRegex(ValueError, "m.weight"):
                    quant_audit.load_tensors(d)
        for offsets, total in [([0, 0], 2), ([1, 3], 3), ([0, 2], 1), ([0, 2], 3), ([0, True], 1)]:
            with self.subTest(offsets=offsets, total=total), tempfile.TemporaryDirectory() as d:
                raw_header(d, {"m.weight": dict(dtype="BF16", shape=[1], data_offsets=offsets)}, total)
                with self.assertRaises(ValueError):
                    quant_audit.load_tensors(d)

    def test_malformed_json_and_overlapping_payloads(self):
        malformed = [b'[]', b'{"a":null}', b'{"a":{},"a":{}}', b'{"a":{"dtype":1,"shape":[2]}}',
                     b'{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},'
                     b'"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}']
        for raw in malformed:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as d:
                raw_header(d, raw, 4)
                with self.assertRaises(ValueError):
                    quant_audit.load_tensors(d)

    def test_shard_index_is_authoritative(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, {"one.weight": ("BF16", [2])}, {})
            path = Path(d, "model.safetensors.index.json")
            raw_header(d, {"two.weight": dict(dtype="BF16", shape=[2], data_offsets=[0, 4])}, 4, "more.safetensors")
            index = {"one.weight": "model.safetensors", "two.weight": "more.safetensors"}
            path.write_text(json.dumps({"weight_map": index}))
            self.assertTrue(quant_audit.audit(d)["loadable_without_precision_loss"])
            # An unlisted sidecar is not part of an indexed model.
            path.write_text(json.dumps({"weight_map": {"one.weight": "model.safetensors"}}))
            self.assertEqual(quant_audit.audit(d)["precision_mix"], {"BF16": 1})
            for bad in [{}, None, {"one.weight": "../model.safetensors"},
                        {**index, "two.weight": "missing.safetensors"},
                        {**index, "wrong": "more.safetensors"},
                        {"one.weight": "more.safetensors", "two.weight": "model.safetensors"}]:
                with self.subTest(index=bad), self.assertRaises(ValueError):
                    path.write_text(json.dumps({"weight_map": bad}))
                    quant_audit.audit(d)

    def test_no_silent_coercion_or_ignored_overrides(self):
        q = {"group_size": 64, "bits": 4}
        t = packed("lm_head", 8, 64, 4)
        for key, value in (("bits", 4.5), ("bits", "4"), ("bits", True), ("group_size", 64.1),
                           ("lm_head", 8), ("lm_head", True), ("lm_head", {"bit": 8}),
                           ("lm_head", {"bits": -4}), ("lm_head", False)):
            with self.subTest(key=key, value=value):
                r = self.run_audit(t, {**q, key: value})
                self.assertFalse(r["loadable_without_precision_loss"])
                self.assertTrue(r["errors"])
        r = self.run_audit({"lm_head.weight": ("BF16", [8, 64])}, {**q, "lm_head": {"bits": 4}})
        self.assertFalse(r["loadable_without_precision_loss"])

    def test_supported_shapes_and_storage_types(self):
        q = {"group_size": 64, "bits": 4}
        for dtype in ("F16", "F32"):
            self.assertFalse(self.run_audit(packed("lm_head", 8, 64, 4, scale=dtype), q)["loadable_without_precision_loss"])
        t = packed("lm_head", 8, 64, 4, experts=2)
        for key, (dtype, shape) in t.items():
            t[key] = (dtype, [3] + shape)
        self.assertFalse(self.run_audit(t, q)["loadable_without_precision_loss"])
        for name in ("gate", "shared_expert_gate"):
            r = self.run_audit(packed(f"{L}.mlp.{name}", 8, 64, 4, experts=2), q)
            self.assertFalse(r["loadable_without_precision_loss"])

    def test_mlx_quantization_takes_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, packed("lm_head", 8, 64, 8), {})
            cfg = {"quantization": {"lm_head": {"bits": 8, "group_size": 64}},
                   "quantization_config": {"bits": 4, "group_size": 64}}
            Path(d, "config.json").write_text(json.dumps(cfg))
            self.assertEqual(quant_audit.audit(d)["precision_mix"], {"8-bit g64": 1})
            del cfg["quantization"]
            cfg["quantization_config"]["bits"] = 8
            Path(d, "config.json").write_text(json.dumps(cfg))
            self.assertEqual(quant_audit.audit(d)["precision_mix"], {"8-bit g64": 1})

    def test_module_specific_storage_rules(self):
        q = {"bits": 4, "group_size": 64}
        for name in ("lm_head", L + ".linear_attn.in_proj_a", L + ".mlp.shared_expert_gate"):
            r = self.run_audit({name + ".weight": ("BF16", [1, 64])}, q)
            self.assertEqual(r["status"], {"unsupported": 1}, name)
        for name in (L + ".mlp.gate", L + ".self_attn.q_norm", L + ".self_attn.indexer.k_layernorm",
                     "language_model.model.hyper_connection_mixer.hc_norm"):
            r = self.run_audit({name + ".weight": ("F16", [16, 64])}, q)
            self.assertFalse(r["loadable_without_precision_loss"], name)
        self.assertFalse(self.run_audit(packed(L + ".linear_attn.norm", 8, 64, 4), q)["loadable_without_precision_loss"])
        for name, experts in ((L + ".mlp.switch_mlp.gate_proj", None), (L + ".mlp.shared_expert.up_proj", 2),
                              (L + ".mlp.shared_expert_gate", None), ("lm_head", 2)):
            r = self.run_audit(packed(name, 8, 64, 4, experts=experts), q)
            self.assertFalse(r["loadable_without_precision_loss"], name)

    def test_cpu_embeddings_and_side_modules(self):
        for name in ("model.embed_tokens", "language_model.model.embed_tokens",
                     L + ".ple.ple_embedding.ngram_embedding.2", L + ".ple.ple_embedding.ngram_embedding.shards.0"):
            for dtype in ("BF16", "F16", "F32"):
                for bits in (4, 8):
                    r = self.run_audit(packed(name, 8, 64, bits, scale=dtype), {"bits": bits, "group_size": 64})
                    self.assertEqual(r["loadable_without_precision_loss"], bits == 4, (name, dtype, bits))
            r = self.run_audit(packed(name, 8, 64, 4, experts=3), {"bits": 4, "group_size": 64})
            self.assertFalse(r["loadable_without_precision_loss"])
        t = {"model.visual.x.weight": ("F16", [16, 16]), "model.mtp.y.weight": ("BF16", [16])}
        r = self.run_audit(t, {})
        self.assertEqual(r["status"], {"out_of_scope": 2})
        self.assertFalse(r["loadable_without_precision_loss"])
        t.update(packed("lm_head", 8, 64, 4))
        r = self.run_audit(t, {"bits": 4, "group_size": 64})
        self.assertTrue(r["loadable_without_precision_loss"], r)
        self.assertEqual(r["blocked"], [])

    def test_header_must_be_plain_utf8(self):
        header = json.dumps({"w.weight": dict(dtype="F16", shape=[1], data_offsets=[0, 2])})
        for encoding in ("utf-8-sig", "utf-16", "utf-32"):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as d:
                raw_header(d, header.encode(encoding), 2)
                with self.assertRaises(ValueError):
                    quant_audit.load_tensors(d)

    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "model.safetensors").write_bytes(b"\x10\x00")
            with self.assertRaises(ValueError):
                quant_audit.load_tensors(d)


if __name__ == "__main__":
    unittest.main()
