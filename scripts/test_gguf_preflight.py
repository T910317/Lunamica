"""Offline fixtures: tiny synthetic GGUF files, no real weights."""

import contextlib
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gguf_preflight as gp

# Wire-format fixtures are intentionally independent of the preflight's tables.
SCALARS = {2: "<H", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 12: "<d"}
BLOCKS = {0: (1, 4), 2: (32, 18), 26: (1, 4), 30: (1, 2), 40: (64, 36)}


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, vtype, value):
    out = _str(key) + struct.pack("<I", vtype)
    if vtype == 8:
        return out + _str(value)
    if vtype == 9:
        itype, items = value
        body = b"".join(_str(i) if itype == 8 else struct.pack(SCALARS[itype], i) for i in items)
        return out + struct.pack("<IQ", itype, len(items)) + body
    return out + struct.pack(SCALARS[vtype], value)


def make_gguf(path, arch="qwen35", tensors=(("blk.0.ffn.weight", (64, 2), 2),),
              extra=(), truncate=0, template=True, vocab=100, metadata=True, version=3,
              overrides=None):
    kvs = [_kv("general.architecture", 8, arch),
           _kv("tokenizer.ggml.model", 8, "gpt2"),
           _kv("tokenizer.ggml.tokens", 9, (8, [f"t{i}" for i in range(vocab)])),
           _kv("tokenizer.ggml.merges", 9, (8, ["a b"])),
           _kv("tokenizer.ggml.eos_token_id", 4, 2)]
    if template:
        kvs.append(_kv("tokenizer.chat_template", 8, "{{ messages }}"))
    if not metadata:
        kvs = []
    for key, spec in (overrides or {}).items():
        kvs = [entry for entry in kvs if not entry.startswith(_str(key))]
        if spec is not None:
            kvs.append(_kv(key, *spec))
    kvs += [_kv(*e) for e in extra]
    infos, offset, sizes = b"", 0, []
    for name, shape, ttype in tensors:
        block, size = BLOCKS[ttype]
        n = math.prod(shape) // block * size
        infos += _str(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<IQ", ttype, offset)
        sizes.append(n)
        offset += (n + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * (-len(head) % 32)
    data = b"".join(b"\1" * n + b"\0" * (-n % 32) for n in sizes)
    blob = head + data
    Path(path).write_bytes(blob[: len(blob) - truncate] if truncate else blob)


def split_meta(index, count=2, tensors=2):
    return (("split.no", 2, index), ("split.count", 2, count), ("split.tensors.count", 5, tensors))


class GGUFPreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_file_passes_and_is_untouched(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("blk.0.ffn.weight", (64, 4), 2), ("token_embd.weight", (64, 100), 30),
                              ("blk.0.attn_norm.weight", (64,), 0)))
        before = p.read_bytes()
        r = gp.analyse(p)
        self.assertTrue(r["ok"], r["blockers"])
        self.assertEqual(r["lunamica_model_type"], "qwen3_5")
        self.assertIs(r["conversion_verified"], False)
        self.assertEqual(r["vocab_size"], 100)
        self.assertEqual(r["special_tokens"], {"eos_token_id": 2})
        self.assertEqual(r["formats"]["BF16"]["path"], "quant")
        self.assertEqual(r["formats"]["Q4_0"]["path"], "requant")
        self.assertTrue(any("有損" in w for w in r["warnings"]))
        self.assertEqual(p.read_bytes(), before)
        self.assertEqual(sorted(x.name for x in self.dir.iterdir()), ["m.gguf"])

    def test_unknown_arch_and_missing_template(self):
        p = self.dir / "m.gguf"
        make_gguf(p, arch="llama", template=False)
        r = gp.analyse(p)
        self.assertFalse(r["ok"])
        self.assertTrue(any("llama" in b for b in r["blockers"]))
        self.assertTrue(any("模板" in w for w in r["warnings"]))

    def test_truncated_data(self):
        p = self.dir / "m.gguf"
        make_gguf(p, truncate=40)  # past the 24 padding bytes
        r = gp.analyse(p)
        self.assertTrue(any("截斷" in b for b in r["blockers"]), r["blockers"])
        self.assertIsNone(r["estimate"]["output_bytes"])

    def test_truncated_header(self):
        p = self.dir / "m.gguf"
        make_gguf(p)
        p.write_bytes(p.read_bytes()[:40])
        r = gp.analyse(p)
        self.assertFalse(r["ok"])
        self.assertIn("提前結束", r["blockers"][0])

    def test_not_gguf(self):
        p = self.dir / "m.gguf"
        p.write_bytes(b"PK\3\4 not a gguf")
        self.assertIn("不是 GGUF", gp.analyse(p)["blockers"][0])

    def test_unknown_tensor_type(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("w.weight", (64, 2), 0),))
        raw = bytearray(p.read_bytes())
        i = raw.find(b"w.weight") + len(b"w.weight") + 4 + 16
        raw[i:i + 4] = struct.pack("<I", 999)
        p.write_bytes(bytes(raw))
        r = gp.analyse(p)
        self.assertTrue(any("未知張量格式 999" in b for b in r["blockers"]))
        self.assertIsNone(r["estimate"]["output_bytes"])
        self.assertIsNone(r["formats"]["unknown(999)"]["bytes"])

    def test_missing_shard(self):
        a = self.dir / "m-00001-of-00002.gguf"
        make_gguf(a, extra=(("split.count", 2, 2),))
        r = gp.analyse(a)
        self.assertIn("缺少分片 m-00002-of-00002.gguf", r["blockers"])
        self.assertIsNone(r["estimate"]["peak_ram_bytes"])

    def test_shards_merge_and_duplicate(self):
        a = self.dir / "m-00001-of-00002.gguf"
        b = self.dir / "m-00002-of-00002.gguf"
        make_gguf(a, tensors=(("x.weight", (64, 2), 30),), extra=split_meta(0))
        make_gguf(b, tensors=(("y.weight", (64, 2), 30),), metadata=False, extra=split_meta(1))
        r = gp.analyse(b)
        self.assertTrue(r["ok"], r["blockers"])
        self.assertEqual(r["tensor_count"], 2)
        make_gguf(b, tensors=(("x.weight", (64, 2), 30),), metadata=False, extra=split_meta(1))
        self.assertTrue(any("重複" in x for x in gp.analyse(a)["blockers"]))

    def test_existing_output_not_overwritten(self):
        p = self.dir / "m.gguf"
        make_gguf(p)
        out = self.dir / "out"
        out.mkdir()
        (out / "model.safetensors").write_bytes(b"x")
        self.assertTrue(any("不覆蓋" in b for b in gp.analyse(p, out)["blockers"]))

    def test_cli_exit_code(self):
        p = self.dir / "m.gguf"
        make_gguf(p, arch="llama")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(gp.main([str(p), "--json"]), 2)
        self.assertIn("llama", out.getvalue())

    def test_invalid_fields_return_json_blocker(self):
        p = self.dir / "m.gguf"
        for key, spec in [
            ("general.alignment", (4, 0)), ("general.alignment", (4, 24)),
            ("general.alignment", (8, "bad")), ("general.architecture", (9, (8, ["qwen35"]))),
            ("tokenizer.ggml.tokens", (9, (4, [1] * 65))), ("tokenizer.ggml.tokens", (8, "bad")),
            ("tokenizer.ggml.model", None), ("tokenizer.ggml.merges", (9, (8, []))),
            ("tokenizer.ggml.scores", (9, (6, [0.0]))), ("tokenizer.ggml.token_type", (9, (5, [0]))),
            ("tokenizer.ggml.eos_token_id", (4, 100)), ("tokenizer.ggml.eos_token_id", (7, True)),
        ]:
            with self.subTest(key=key, spec=spec):
                make_gguf(p, overrides={key: spec})
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(gp.main([str(p), "--json"]), 2)
                self.assertIn(key, " ".join(json.loads(out.getvalue())["blockers"]))

    def test_duplicate_keys_and_invalid_dimensions(self):
        p = self.dir / "m.gguf"
        make_gguf(p, extra=(("general.architecture", 8, "qwen35"),))
        self.assertIn("重複", gp.analyse(p)["blockers"][0])
        for shape in ((), (0,), (1, 2, 3, 4, 5)):
            with self.subTest(shape=shape):
                make_gguf(p, tensors=(("x", shape, 0),))
                self.assertFalse(gp.analyse(p)["ok"])

    def test_no_tensors_or_non_model(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=())
        self.assertFalse(gp.analyse(p)["ok"])
        make_gguf(p, extra=(("general.type", 8, "adapter"),))
        self.assertFalse(gp.analyse(p)["ok"])

    def test_ggml_row_alignment_and_size(self):
        # Products divisible by the block size still need complete blocks per row.
        self.assertIsNone(gp.tensor_bytes({"shape": [16, 2], "type_id": 2}))
        for type_id, width, size in [(2, 32, 18), (12, 256, 144), (14, 256, 210),
                                     (23, 256, 136), (39, 32, 17), (40, 64, 36)]:
            with self.subTest(type_id=type_id):
                self.assertEqual(gp.tensor_bytes({"shape": [width, 2, 3], "type_id": type_id}), size * 6)
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("x.weight", (32, 2), 2),))
        self.assertIn("64", " ".join(gp.analyse(p)["blockers"]))

    def test_array_skip_checks_remaining_bytes(self):
        p = self.dir / "m.gguf"
        # The declared element count fits, but count * sizeof(double) does not.
        make_gguf(p, tensors=(), extra=(("other", 9, (12, [0] * 65)),))
        p.write_bytes(p.read_bytes()[:-200])
        with self.assertRaisesRegex(gp.GGUFError, "提前結束"):
            gp.read_header(p)

    def test_nvfp4_payload_exact_size_and_read_boundary(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("x.weight", (64, 2), 40),))
        # Two 36-byte blocks occupy 96 bytes with alignment padding.
        data_start = p.stat().st_size - 96
        p.write_bytes(p.read_bytes()[:data_start + 72])
        take = gp._Reader.take

        def header_only(reader, n):
            self.assertLessEqual(reader.fh.tell() + n, data_start)
            return take(reader, n)

        with patch.object(gp._Reader, "take", header_only):
            r = gp.analyse(p)
            self.assertTrue(r["ok"], r["blockers"])
            self.assertEqual(r["formats"]["NVFP4"]["bytes"], 72)
            self.assertEqual(r["estimate"]["required_disk_bytes"], 144)
            p.write_bytes(p.read_bytes()[:-1])
            self.assertIn("截斷", " ".join(gp.analyse(p)["blockers"]))

    def test_unsupported_target_is_not_requantized(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("x.weight", (64, 2), 26),))
        r = gp.analyse(p)
        self.assertFalse(r["ok"])
        self.assertEqual(r["formats"]["I32"]["path"], "unsupported")
        self.assertIsNone(r["estimate"]["output_bytes"])

    def test_offsets_overlap_and_alignment(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("a.weight", (64, 2), 2), ("b.weight", (64, 2), 2)))
        data = bytearray(p.read_bytes())
        pos = data.index(b"b.weight") + len(b"b.weight") + 4 + 16 + 4
        struct.pack_into("<Q", data, pos, 1)
        p.write_bytes(data)
        errors = " ".join(gp.analyse(p)["blockers"])
        self.assertIn("重疊", errors)
        self.assertIn("對齊", errors)
        struct.pack_into("<Q", data, pos, 128)
        p.write_bytes(data + bytes(32))
        self.assertIn("位移", " ".join(gp.analyse(p)["blockers"]))

    def test_split_validation_checks_each_shard(self):
        a = self.dir / "m-00001-of-00002.gguf"
        b = self.dir / "m-00002-of-00002.gguf"
        make_gguf(a, extra=split_meta(0))
        for kwargs, key in [
            (dict(extra=split_meta(0)), "split.no"),
            (dict(extra=split_meta(1, count=3)), "split.count"),
            (dict(extra=split_meta(1, tensors=3)), "split.tensors.count"),
            (dict(extra=split_meta(1), arch="lfm3"), "general.architecture"),
            (dict(extra=split_meta(1), version=2), "版本"),
            (dict(metadata=False), "split.no"),
        ]:
            with self.subTest(key=key):
                make_gguf(b, tensors=(("y.weight", (64, 2), 30),), **kwargs)
                self.assertIn(key, " ".join(gp.analyse(b)["blockers"]))

    def test_requested_shard_must_be_in_range(self):
        make_gguf(self.dir / "m-00001-of-00001.gguf")
        for name in ("m-00000-of-00001.gguf", "m-00002-of-00001.gguf", "m-00000-of-00000.gguf"):
            report = gp.analyse(self.dir / name)
            self.assertFalse(report["ok"])
            self.assertTrue(report["blockers"])
        p = self.dir / "m.gguf"
        make_gguf(p, extra=split_meta(1, count=1, tensors=1))
        self.assertIn("split.no", " ".join(gp.analyse(p)["blockers"]))
        make_gguf(p, extra=split_meta(0))  # first shard renamed as a single file
        report = gp.analyse(p)
        self.assertIn("split.count", " ".join(report["blockers"]))
        self.assertIsNone(report["estimate"]["output_bytes"])

    def test_metadata_only_first_shard_and_v2(self):
        a = self.dir / "m-00001-of-00002.GGUF"
        b = self.dir / "m-00002-of-00002.GGUF"
        make_gguf(a, version=2, tensors=(), extra=split_meta(0, tensors=1))
        make_gguf(b, version=2, metadata=False, extra=split_meta(1, tensors=1))
        r = gp.analyse(b)
        self.assertTrue(r["ok"], r["blockers"])
        self.assertEqual(r["shards"], [a.name, b.name])

    def test_unverified_moe_architectures_are_not_auto_mapped(self):
        p = self.dir / "m.gguf"
        for arch in ("qwen35moe", "qwen4exp"):
            make_gguf(p, arch=arch)
            r = gp.analyse(p)
            self.assertFalse(r["ok"])
            self.assertIsNone(r["lunamica_model_type"])
            self.assertIn(arch, " ".join(r["blockers"]))
            self.assertEqual(r["estimate"]["output_bytes"], 72)

    def test_peak_is_maximum_working_set_not_most_elements(self):
        p = self.dir / "m.gguf"
        make_gguf(p, tensors=(("a.weight", (64, 2), 30), ("b_norm.weight", (120,), 30)))
        r = gp.analyse(p)
        self.assertEqual(r["estimate"]["output_bytes"], 72 + 240)
        self.assertEqual(r["estimate"]["peak_ram_bytes"], 480 + 240)
        self.assertEqual(r["estimate"]["peak_tensor"], "b_norm.weight")
        self.assertEqual(r["formats"]["BF16"]["path"], "mixed")
        self.assertEqual(r["formats"]["BF16"]["lossy_bytes"], 256)

    def test_output_must_be_directory_and_space_is_checked_at_existing_ancestor(self):
        p = self.dir / "m.gguf"
        make_gguf(p)
        self.assertFalse(gp.analyse(p, p)["ok"])
        output = self.dir / "new" / "nested"
        with patch.object(gp.shutil, "disk_usage") as usage:
            usage.return_value.free = 1
            report = gp.analyse(p, output)
            usage.assert_called_once_with(self.dir)
        self.assertIn("目的地", " ".join(report["blockers"]))
        self.assertFalse(output.parent.exists())
        output.parent.symlink_to(self.dir / "unavailable")
        self.assertFalse(gp.analyse(p, output)["ok"])


if __name__ == "__main__":
    unittest.main()
