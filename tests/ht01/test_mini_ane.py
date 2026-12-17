"""Host-only checks for mini_ane.py's fixture and failure detection."""
import json
import math
import struct
import subprocess
import unittest
from unittest.mock import MagicMock, patch

import mini_ane as ane
import mini_model as mini


def example():
    # Group 0 = 0.45, group 28 = 0.90, four distinct branch deltas.
    return {"arch": "qwen4", "gpu_argmax": 31,
            "top": [[31, .9], [13, .475], [17, .2], [19, .1], [21, .04], [23, .01]]}


class TestMiniAne(unittest.TestCase):
    def test_nonzero_sparse_layout(self):
        # Exercise allocation and the real customizer without creating any files.
        directory = MagicMock()
        with patch.object(mini.SparseWeights, "write", autospec=True) as write:
            mini.create_model(directory, customize=ane.nonzero_branches)
        w = write.call_args.args[0]
        config = json.loads((directory / "config.json").write_text.call_args.args[0])
        self.assertGreaterEqual(config["max_position_embeddings"], max(ane.EXTRA))
        for offset, data in w.writes:
            if offset < 0 or offset + len(data) > w.size:
                self.fail(f"bad synthetic write at {offset}")
        changed = dict(w.writes)
        for layer, proj, row, value in [(0, "linear_attn.out_proj", 64, 1/128),
                                        (1, "self_attn.o_proj", 128, 1/256)]:
            name = f"model.layers.{layer}.{proj}."
            index = row * 64 + 32
            def block(suffix, width):
                return changed[w.header[name + suffix]["data_offsets"][0] + index * width]

            def bf16(suffix):
                return struct.unpack("<f", b"\0\0" + block(suffix, 2))[0]

            codes = block("weight", 64)
            self.assertEqual(len(codes), 64)
            self.assertEqual(sum(codes) / 64 * bf16("scales") + bf16("biases"), value)

    def test_rank_one_flip_and_gpu_control(self):
        result = example()
        reference = ane.check_scores(result, True)
        ane.check_scores(result, True, reference)
        result.update(gpu_argmax=13, top=result["top"][1:] + [[0, 0]])
        ane.check_scores(result, False)
        with self.assertRaises(AssertionError):
            ane.check_scores(result, True)

    def test_lost_branch_wrong_row_and_inconsistent_argmax(self):
        for token, replacement in [(31, .9 * 33 / 32), (13, math.nan), (17, 0), (19, 0), (21, 0), (23, 0)]:
            result = example()
            result["top"] = [[t, replacement if token == t else s] for t, s in result["top"]]
            with self.subTest(token=token), self.assertRaises(AssertionError):
                ane.check_scores(result, True)
        result = example()
        result["gpu_argmax"] = 13
        with self.assertRaises(AssertionError):
            ane.check_scores(result, True)

    def test_gpu_mismatch_even_when_peft_identity_holds(self):
        reference = ane.check_scores(example(), True)
        reference[17] += .01
        with self.assertRaises(AssertionError):
            ane.check_scores(example(), True, reference)

    def test_absent_packs_loaded_only_and_dispatch_are_distinct(self):
        gpu = "[qwen4] native lm_head PEFT enabled\n[mometal] Model: qwen4 | f16 KV\n"
        loaded = gpu + ane.LOADED + " from fixture\n"
        pair = "[qwen4 ane profile] 321+320 tok: span 10.0 ms\n"
        triple = "[qwen4 ane profile] 2048+2048+2048 tok: span 20.0 ms\n"
        ane.check_dispatch(gpu, None)
        ane.check_dispatch(loaded, [])
        ane.check_dispatch(loaded + pair, ane.CASES[641])
        ane.check_dispatch(loaded + triple + pair, ane.EXTRA[6785])
        for log, expected in [(gpu, []), (loaded, None), (loaded, ["321+320"]), (gpu + pair, ["321+320"]),
                              (loaded + pair, []), (loaded + pair, ane.CASES[640]),
                              (loaded + pair + triple, ane.EXTRA[6785]),
                              (loaded.replace("rows, out", "rows, sh, out"), []),
                              (loaded.replace("f16 KV", "kv8 KV"), [])]:
            with self.subTest(log=log, expected=expected), self.assertRaises(AssertionError):
                ane.check_dispatch(log, expected)

    def test_rejection_must_not_count_fallback_crash_or_unrelated_error(self):
        reason = "contents do not match mometal.sum"
        ane.check_rejection(subprocess.CompletedProcess([], 1, "", reason), reason)
        for code, out, err in [(0, "{}", reason), (-9, "", reason), (1, "", "wrong flag"), (1, "{}", reason)]:
            with self.subTest(code=code, err=err), self.assertRaises(AssertionError):
                ane.check_rejection(subprocess.CompletedProcess([], code, out, err), reason)


if __name__ == "__main__":
    unittest.main()
