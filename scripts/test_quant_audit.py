"""Synthetic safetensors headers only. No weights are downloaded or read."""

import json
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


def write(directory, tensors, quantization):
    header = {k: dict(dtype=d, shape=s, data_offsets=[0, 0]) for k, (d, s) in tensors.items()}
    header["__metadata__"] = {"format": "mlx"}
    raw = json.dumps(header).encode()
    Path(directory, "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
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
        self.assertEqual(blocked, {f"{L}.mlp.switch_mlp.up_proj", f"{L}.mlp.shared_expert.up_proj", "lm_head"})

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

    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "model.safetensors").write_bytes(b"\x10\x00")
            with self.assertRaises(ValueError):
                quant_audit.load_tensors(d)


if __name__ == "__main__":
    unittest.main()
