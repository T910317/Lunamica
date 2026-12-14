"""Offline fixtures: tiny synthetic GGUF files, no real weights."""

import contextlib
import io
import struct
import tempfile
import unittest
from pathlib import Path

import gguf_preflight as gp


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key, vtype, value):
    out = _str(key) + struct.pack("<I", vtype)
    if vtype == 8:
        return out + _str(value)
    if vtype == 9:
        itype, items = value
        body = b"".join(_str(i) if itype == 8 else struct.pack(gp._SCALARS[itype], i) for i in items)
        return out + struct.pack("<IQ", itype, len(items)) + body
    return out + struct.pack(gp._SCALARS[vtype], value)


def make_gguf(path, arch="qwen35moe", tensors=(("blk.0.ffn.weight", (64, 2), 2),),
              extra=(), truncate=0, template=True, vocab=100):
    kvs = [_kv("general.architecture", 8, arch),
           _kv("tokenizer.ggml.model", 8, "gpt2"),
           _kv("tokenizer.ggml.tokens", 9, (8, [f"t{i}" for i in range(vocab)])),
           _kv("tokenizer.ggml.merges", 9, (8, ["a b"])),
           _kv("tokenizer.ggml.eos_token_id", 4, 2)]
    if template:
        kvs.append(_kv("tokenizer.chat_template", 8, "{{ messages }}"))
    kvs += [_kv(*e) for e in extra]
    infos, offset, sizes = b"", 0, []
    for name, shape, ttype in tensors:
        t = {"shape": list(shape), "type_id": ttype}
        n = gp.tensor_bytes(t)
        infos += _str(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<IQ", ttype, offset)
        sizes.append(n)
        offset += (n + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    head += b"\0" * (-len(head) % 32)
    data = b"".join(b"\1" * n + b"\0" * (-n % 32) for n in sizes)
    blob = head + data
    Path(path).write_bytes(blob[: len(blob) - truncate] if truncate else blob)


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
        self.assertEqual(r["lunamica_model_type"], "qwen4_moe")
        self.assertEqual(r["vocab_size"], 100)
        self.assertEqual(r["special_tokens"], {"eos_token_id": 2})
        self.assertEqual(r["formats"]["BF16"]["path"], "copy")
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
        self.assertTrue(any("未知張量格式 999" in b for b in gp.analyse(p)["blockers"]))

    def test_missing_shard(self):
        a = self.dir / "m-00001-of-00002.gguf"
        make_gguf(a, extra=(("split.count", 2, 2),))
        r = gp.analyse(a)
        self.assertIn("缺少分片 m-00002-of-00002.gguf", r["blockers"])

    def test_shards_merge_and_duplicate(self):
        a = self.dir / "m-00001-of-00002.gguf"
        b = self.dir / "m-00002-of-00002.gguf"
        make_gguf(a, tensors=(("x.weight", (64, 2), 30),))
        make_gguf(b, tensors=(("y.weight", (64, 2), 30),))
        r = gp.analyse(b)
        self.assertTrue(r["ok"], r["blockers"])
        self.assertEqual(r["tensor_count"], 2)
        make_gguf(b, tensors=(("x.weight", (64, 2), 30),))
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


if __name__ == "__main__":
    unittest.main()
