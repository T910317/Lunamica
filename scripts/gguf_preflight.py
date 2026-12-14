"""Read-only GGUF preflight for a future GGUF -> Lunamica conversion.

Reads only the GGUF header, metadata and tensor table (never tensor data) and
reports what a conversion would face: architecture, shards, tensor formats,
vocabulary, special tokens, chat template, disk and peak-memory estimates, and
the exact reasons a conversion cannot start. Nothing is written anywhere.

Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# ggml_type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# How each source format reaches Lunamica's MLX layout (affine, group 64,
# BF16 scales and biases). "copy": bit-exact repack. "requant": the source
# grid cannot be expressed in the target grid, so values are dequantized and
# re-quantized (lossy, and precision already lost in the GGUF never returns).
PATHS = {
    "F32": ("copy", "保留原值；量化矩陣再另行量化"),
    "F16": ("copy", "保留原值；量化矩陣再另行量化"),
    "BF16": ("copy", "保留原值；量化矩陣再另行量化"),
    "Q4_0": ("requant", "32 元一組；目前載入器固定 64 元一組，相鄰兩組尺度不同，須重新量化"),
    "Q4_1": ("requant", "32 元一組（尺度加最小值）；要支援 32 元分組核心才能無損搬移"),
    "Q8_0": ("requant", "32 元一組 8 位；目前主矩陣路徑只吃 4 位，須重新量化"),
    "Q4_K": ("requant", "256 元超塊、6 位子尺度；尺度乘積需捨入，且分組大小不同"),
    "Q5_K": ("requant", "5 位格點無法放進 4 位"),
    "Q6_K": ("requant", "16 元子塊、6 位格點無法放進 4 位"),
}
LOSSY_DEFAULT = ("requant", "非線性或多層尺度格點，只能解量化後重新量化")

# GGUF general.architecture -> Lunamica model_type candidates (src/core/runtime.mm).
# Only names listed here pass; anything else is reported as unknown. The GGUF
# names are unverified until a real file of each family is inspected on the Mac.
ARCH_TO_MODEL_TYPE = {
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen4_moe",
    "qwen4moe": "qwen4_moe",
    "lfm3": "lfm3",
}

SHARD = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.I)

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
STRING, ARRAY = 8, 9
KEEP_ARRAY = 64  # small arrays are kept whole; big ones (vocab) only counted


class GGUFError(Exception):
    pass


class _Reader:
    def __init__(self, fh, size):
        self.fh, self.size = fh, size

    def take(self, n):
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFError(f"檔案在位移 {self.fh.tell()} 提前結束（截斷或下載未完成）")
        return data

    def scalar(self, vtype):
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def u32(self):
        return self.scalar(4)

    def u64(self):
        return self.scalar(10)

    def string(self):
        n = self.u64()
        if n > self.size:
            raise GGUFError(f"字串長度 {n} 超過檔案大小，標頭損毀")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        if vtype in _SCALARS:
            return self.scalar(vtype)
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            itype, count = self.u32(), self.u64()
            if count > self.size:
                raise GGUFError(f"陣列長度 {count} 不合理，標頭損毀")
            if itype in _SCALARS and count > KEEP_ARRAY:
                self.fh.seek(struct.calcsize(_SCALARS[itype]) * count, os.SEEK_CUR)
                return {"array_len": count}
            items = [self.value(itype) for _ in range(count)]
            return items if count <= KEEP_ARRAY else {"array_len": count, "head": items[:8]}
        raise GGUFError(f"未知的中繼資料型別 {vtype}")


def read_header(path):
    """Parse one GGUF file's metadata and tensor table without reading tensor data."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        r = _Reader(fh, size)
        if r.take(4) != MAGIC:
            raise GGUFError("不是 GGUF 檔（開頭不是 GGUF）")
        version = r.u32()
        if version >= 0x10000:
            raise GGUFError("大端序 GGUF，Apple Silicon 不適用")
        if version not in (2, 3):
            raise GGUFError(f"不支援的 GGUF 版本 {version}（只讀 v2、v3）")
        n_tensors, n_kv = r.u64(), r.u64()
        if n_tensors > size or n_kv > size:
            raise GGUFError("張量或中繼資料數量不合理，標頭損毀")
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.u32())
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.u64() for _ in range(r.u32())]
            ttype, offset = r.u32(), r.u64()
            tensors.append({"name": name, "shape": dims, "type_id": ttype, "offset": offset})
        align = int(meta.get("general.alignment", DEFAULT_ALIGNMENT)) or DEFAULT_ALIGNMENT
        pos = fh.tell()
        data_start = (pos + align - 1) // align * align
    return {"path": str(path), "size": size, "version": version, "meta": meta,
            "tensors": tensors, "data_start": data_start, "alignment": align}


def tensor_bytes(t):
    info = GGML_TYPES.get(t["type_id"])
    if info is None:
        return None
    _, block, nbytes = info
    n = 1
    for d in t["shape"]:
        n *= d
    if t["shape"] and t["shape"][0] % block:
        return None
    return n // block * nbytes


def shard_paths(path):
    m = SHARD.match(path.name)
    if not m:
        return [path], []
    count = int(m["count"])
    paths = [path.with_name(f"{m['stem']}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    missing = [p.name for p in paths if not p.exists()]
    return [p for p in paths if p.exists()], missing


def elements(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def target_bytes(t):
    """Bytes in the Lunamica layout: 2-D weights at 4-bit g64 + BF16 scales/biases, rest BF16/F32."""
    n = elements(t["shape"])
    if len(t["shape"]) >= 2 and t["shape"][0] % 64 == 0 and t["name"].endswith(".weight") \
            and "norm" not in t["name"]:
        return n // 2 + (n // 64) * 4
    return n * 2


def analyse(path, out_dir=None):
    path = Path(path)
    blockers, warnings = [], []
    files, missing = shard_paths(path)
    for name in missing:
        blockers.append(f"缺少分片 {name}")
    headers = []
    for f in files:
        try:
            headers.append(read_header(f))
        except (GGUFError, OSError) as exc:
            blockers.append(f"{f.name}: {exc}")
    if not headers:
        return {"source": str(path), "ok": False, "blockers": blockers, "warnings": warnings}

    meta = headers[0]["meta"]
    split_count = meta.get("split.count")
    if split_count is not None and split_count != len(files) + len(missing):
        blockers.append(f"中繼資料寫 {split_count} 個分片，檔名推得 {len(files) + len(missing)} 個")

    tensors, seen = [], set()
    for h in headers:
        spans = []
        for t in h["tensors"]:
            if t["name"] in seen:
                blockers.append(f"張量 {t['name']} 重複出現")
            seen.add(t["name"])
            info = GGML_TYPES.get(t["type_id"])
            t["type"] = info[0] if info else f"unknown({t['type_id']})"
            nbytes = tensor_bytes(t)
            if info is None:
                blockers.append(f"{t['name']}: 未知張量格式 {t['type_id']}")
            elif nbytes is None:
                blockers.append(f"{t['name']}: 形狀 {t['shape']} 不是 {t['type']} 區塊大小的倍數")
            else:
                start = h["data_start"] + t["offset"]
                if t["offset"] % h["alignment"]:
                    blockers.append(f"{t['name']}: 位移未對齊 {h['alignment']}")
                if start + nbytes > h["size"]:
                    blockers.append(f"{t['name']}: 資料超出檔尾（{Path(h['path']).name} 可能被截斷）")
                spans.append((t["offset"], t["offset"] + nbytes, t["name"]))
            t["bytes"] = nbytes
            tensors.append(t)
        spans.sort()
        for a, b in zip(spans, spans[1:]):
            if b[0] < a[1]:
                blockers.append(f"{a[2]} 與 {b[2]} 的資料區重疊")
    expected = meta.get("split.tensors.count")
    if expected is not None and not missing and expected != len(tensors):
        blockers.append(f"中繼資料寫 {expected} 個張量，實際讀到 {len(tensors)} 個")

    arch = meta.get("general.architecture")
    model_type = ARCH_TO_MODEL_TYPE.get(arch)
    if arch is None:
        blockers.append("缺少 general.architecture")
    elif model_type is None:
        blockers.append(f"架構 {arch} 不在 Lunamica 支援清單（{', '.join(sorted(ARCH_TO_MODEL_TYPE))}）")

    tokens = meta.get("tokenizer.ggml.tokens")
    vocab = tokens.get("array_len") if isinstance(tokens, dict) else (len(tokens) if tokens else None)
    if vocab is None:
        blockers.append("缺少詞表 tokenizer.ggml.tokens")
    tok_model = meta.get("tokenizer.ggml.model")
    if tok_model not in (None, "gpt2"):
        warnings.append(f"分詞器 {tok_model} 不是 BPE（gpt2），需另行核對")
    if "tokenizer.ggml.merges" not in meta and tok_model == "gpt2":
        blockers.append("BPE 分詞器缺少 merges")
    special = {k.rsplit(".", 1)[-1]: v for k, v in meta.items()
               if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    if "eos_token_id" not in special:
        warnings.append("沒有 eos_token_id，生成可能停不下來")
    if "tokenizer.chat_template" not in meta:
        warnings.append("沒有內嵌聊天模板，需另外提供")

    formats = Counter()
    for t in tensors:
        formats[t["type"]] += t["bytes"] or 0
    paths = {}
    for name in formats:
        kind, why = PATHS.get(name, LOSSY_DEFAULT)
        paths[name] = {"path": kind, "note": why, "bytes": formats[name]}
    lossy = sum(v["bytes"] for v in paths.values() if v["path"] == "requant")
    if lossy:
        warnings.append(f"{lossy / 2**30:.2f} GiB 權重須解量化再量化（有損），無法還原 GGUF 已丟失的精度")

    out_bytes = sum(target_bytes(t) for t in tensors)
    largest = max(tensors, key=lambda t: elements(t["shape"]), default=None)
    # Streaming conversion holds one tensor's f32 copy plus its packed output.
    peak = elements(largest["shape"]) * 4 + target_bytes(largest) if largest else 0
    report_dir = Path(out_dir) if out_dir else path.parent
    probe = report_dir if report_dir.exists() else report_dir.parent
    free = shutil.disk_usage(probe).free if probe.exists() else None
    need = out_bytes + peak  # output plus one bounded temp tensor
    if free is not None and free < need:
        blockers.append(f"目的地剩 {free / 2**30:.1f} GiB，估計需要 {need / 2**30:.1f} GiB")
    if out_dir and Path(out_dir).is_dir() and any(Path(out_dir).glob("*.safetensors")):
        blockers.append("輸出目錄已有 safetensors 檔，不覆蓋")

    return {
        "source": str(path),
        "ok": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "gguf_version": headers[0]["version"],
        "architecture": arch,
        "lunamica_model_type": model_type,
        "name": meta.get("general.name"),
        "shards": [Path(h["path"]).name for h in headers],
        "source_bytes": sum(h["size"] for h in headers),
        "tensor_count": len(tensors),
        "formats": paths,
        "vocab_size": vocab,
        "tokenizer": tok_model,
        "special_tokens": special,
        "chat_template": "tokenizer.chat_template" in meta,
        "estimate": {
            "output_bytes": out_bytes,
            "peak_ram_bytes": peak,
            "largest_tensor": largest["name"] if largest else None,
            "free_bytes": free,
        },
    }


def human(report):
    gib = lambda n: f"{n / 2**30:.2f} GiB" if n is not None else "?"
    lines = [f"來源 {report['source']}"]
    if "architecture" in report:
        e = report["estimate"]
        lines += [
            f"架構 {report['architecture']} -> {report['lunamica_model_type'] or '不支援'}；GGUF v{report['gguf_version']}",
            f"分片 {len(report['shards'])} 個，共 {gib(report['source_bytes'])}，張量 {report['tensor_count']} 個",
            f"詞表 {report['vocab_size']}（{report['tokenizer']}），特殊 token {report['special_tokens']}，模板 {'有' if report['chat_template'] else '無'}",
            "格式：",
        ]
        for name, v in sorted(report["formats"].items(), key=lambda kv: -kv[1]["bytes"]):
            lines.append(f"  {name:8} {gib(v['bytes']):>11}  {v['path']:7} {v['note']}")
        lines.append(f"估計產物 {gib(e['output_bytes'])}，峰值 RAM 約 {gib(e['peak_ram_bytes'])}（{e['largest_tensor']}），剩餘空間 {gib(e['free_bytes'])}")
    for w in report["warnings"]:
        lines.append(f"注意：{w}")
    for b in report["blockers"]:
        lines.append(f"無法轉換：{b}")
    lines.append("預檢通過（轉換器尚未實作，未寫入任何檔案）" if report["ok"] else "預檢未通過，未寫入任何檔案")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gguf", help="GGUF 檔，分片時給任一片")
    ap.add_argument("--out", help="預計輸出目錄（只檢查空間，不建立）")
    ap.add_argument("--json", action="store_true", help="輸出 JSON")
    args = ap.parse_args(argv)
    report = analyse(args.gguf, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else human(report))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
