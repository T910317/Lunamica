"""Read-only GGUF preflight for a future GGUF -> Lunamica conversion.

Reads only the GGUF header, metadata and tensor table (never tensor data) and
reports what a conversion would face: architecture, shards, tensor formats,
vocabulary, special tokens, chat template, disk and peak-memory estimates, and
the exact reasons a conversion cannot start. Nothing is written anywhere.

Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import Counter, defaultdict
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
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}

# Estimated target layout, not a claim that a converter exists.
ROUTES = {
    "copy": "保留 BF16",
    "cast": "轉成 BF16，可能損失精度",
    "quant": "浮點矩陣量化為 4 位，每 64 元一組",
    "requant": "解量化後重新量化為 4 位，每 64 元一組",
    "dequant": "解量化為 BF16，可能損失精度",
    "unsupported": "無法推估目標格式",
}

# Candidates only. qwen35moe is not the dense qwen3_5 loader. qwen4exp
# alone does not identify a compatible qwen4_moe checkpoint.
ARCH_TO_MODEL_TYPE = {
    "qwen35": "qwen3_5",
    "lfm3": "lfm3",
}

SHARD = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.I)

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
STRING, ARRAY = 8, 9
ARRAY_TYPES = {
    "tokenizer.ggml.tokens": STRING, "tokenizer.ggml.merges": STRING,
    "tokenizer.ggml.scores": 6, "tokenizer.ggml.token_type": 5,
}
META_TYPES = {
    "general.alignment": 4, "general.architecture": STRING, "general.name": STRING,
    "general.type": STRING, "split.no": 2, "split.count": 2, "split.tensors.count": 5,
    "tokenizer.ggml.model": STRING, "tokenizer.chat_template": STRING,
    **dict.fromkeys(ARRAY_TYPES, ARRAY),
}


def is_token_id(key):
    return key.startswith("tokenizer.ggml.") and key.endswith("_token_id")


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

    def skip(self, n):
        if n > self.size - self.fh.tell():
            raise GGUFError(f"檔案在位移 {self.fh.tell()} 提前結束（陣列或字串截斷）")
        self.fh.seek(n, os.SEEK_CUR)

    def string(self, limit=16 * 1024 * 1024):
        n = self.u64()
        if n > self.size - self.fh.tell():
            raise GGUFError(f"檔案在位移 {self.fh.tell()} 提前結束（字串截斷）")
        if n > limit:
            raise GGUFError(f"字串長度 {n} 超過預檢上限 {limit}")
        try:
            return self.take(n).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError("名稱或中繼資料不是有效的 UTF-8") from exc

    def value(self, key, vtype):
        expected = 4 if is_token_id(key) else META_TYPES.get(key)
        if expected is not None and vtype != expected:
            raise GGUFError(f"{key} 型別錯誤（預期 {expected}，讀到 {vtype}）")
        if vtype in _SCALARS:
            return self.scalar(vtype)
        if vtype == STRING:
            if expected is None:
                self.skip(self.u64())
                return None
            return self.string()
        if vtype == ARRAY:
            itype, count = self.u32(), self.u64()
            if expected == ARRAY and itype != ARRAY_TYPES[key]:
                raise GGUFError(f"{key} 陣列元素型別錯誤（預期 {ARRAY_TYPES[key]}，讀到 {itype}）")
            if itype in _SCALARS:
                self.skip(struct.calcsize(_SCALARS[itype]) * count)
            elif itype == STRING:
                if count > (self.size - self.fh.tell()) // 8:
                    raise GGUFError(f"{key} 陣列長度 {count} 不合理")
                # Do not materialize the vocabulary or the merge list.
                for _ in range(count):
                    self.skip(self.u64())
            else:
                raise GGUFError(f"{key} 不支援的陣列元素型別 {itype}")
            return {"array_len": count}
        raise GGUFError(f"未知的中繼資料型別 {vtype}")


def read_header(path):
    """Parse one GGUF file's metadata and tensor table without reading tensor data."""
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        r = _Reader(fh, size)
        if r.take(4) != MAGIC:
            raise GGUFError("不是 GGUF 檔（開頭不是 GGUF）")
        version = r.u32()
        if version >= 0x10000:
            raise GGUFError("大端序 GGUF，Apple Silicon 不適用")
        if version not in (2, 3):
            raise GGUFError(f"不支援的 GGUF 版本 {version}（只讀 v2、v3）")
        n_tensors, n_kv = r.u64(), r.u64()
        # Lower bounds before reading variable-length names and values.
        if 32 * n_tensors + 13 * n_kv > size - fh.tell():
            raise GGUFError("檔案提前結束或張量、中繼資料數量不合理")
        meta = {}
        for _ in range(n_kv):
            key = r.string(65535)
            if not key or "\0" in key:
                raise GGUFError("中繼資料名稱不可為空或含 NUL")
            if key in meta:
                raise GGUFError(f"中繼資料 {key} 重複出現")
            meta[key] = r.value(key, r.u32())
        align = meta.get("general.alignment", DEFAULT_ALIGNMENT)
        if align < 8 or align & (align - 1):
            raise GGUFError("general.alignment 必須是至少 8 的 2 次方值")
        tensors = []
        for _ in range(n_tensors):
            name = r.string(63)
            if not name or "\0" in name:
                raise GGUFError("張量名稱不可為空或含 NUL")
            rank = r.u32()
            if not 1 <= rank <= 4:
                raise GGUFError(f"{name} 維度數 {rank} 不在 1 至 4 之間")
            dims = [r.u64() for _ in range(rank)]
            if not 0 < math.prod(dims) <= 2**63 - 1:
                raise GGUFError(f"{name} 張量形狀 {dims} 無效")
            ttype, offset = r.u32(), r.u64()
            tensors.append({"name": name, "shape": dims, "type_id": ttype, "offset": offset})
        pos = fh.tell()
        data_start = (pos + align - 1) // align * align
    return {"path": str(path), "size": size, "version": version, "meta": meta,
            "tensors": tensors, "data_start": data_start, "alignment": align}


def tensor_bytes(t):
    info = GGML_TYPES.get(t["type_id"])
    if info is None:
        return None
    _, block, nbytes = info
    # GGML checks ne[0], not the product of the dimensions.
    if not t["shape"] or t["shape"][0] % block:
        return None
    return math.prod(t["shape"]) // block * nbytes


def shard_paths(path):
    m = SHARD.match(path.name)
    if not m:
        if not path.is_file():
            raise GGUFError(f"找不到一般檔案 {path}")
        return [path], []
    count = int(m["count"])
    if not 1 <= int(m["no"]) <= count <= 65535:
        raise GGUFError(f"{path.name} 分片編號或總數無效")
    paths, missing = [], []
    for i in range(1, count + 1):
        p = path.with_name(path.name[:m.start("no")] + f"{i:05d}" + path.name[m.end("no"):])
        if p.is_file():
            paths.append(p)
        else:
            missing.append(p.name)
    return paths, missing


def target_layout(t):
    """Estimate one tensor's route and bytes together so their assumptions agree."""
    info = GGML_TYPES.get(t["type_id"])
    if not info or t["bytes"] is None:
        return "unsupported", None
    dtype, block, _ = info
    quantized = block > 1
    if not quantized and dtype not in ("F32", "F16", "BF16"):
        return "unsupported", None
    n = math.prod(t["shape"])
    if len(t["shape"]) >= 2 and t["name"].endswith(".weight") and "norm" not in t["name"]:
        if t["shape"][0] % 64 == 0:
            return ("requant" if quantized else "quant"), n // 2 + (n // 64) * 4
        if quantized:
            return "unsupported", None
    if quantized:
        return "dequant", n * 2
    return ("copy" if dtype == "BF16" else "cast"), n * 2


def check_shards(headers, count, blockers):
    first = headers[0]
    total = sum(len(h["tensors"]) for h in headers)
    if not total:
        blockers.append("沒有可供預檢的模型張量")
    for h in headers:
        name = Path(h["path"]).name
        meta = h["meta"]
        match = SHARD.match(name)
        index = int(match["no"]) - 1 if match else 0
        if count > 1 or any(k.startswith("split.") for k in meta):
            for key, expected in (("split.no", index), ("split.count", count), ("split.tensors.count", total)):
                if key not in meta:
                    blockers.append(f"{name} 缺少 {key}")
                elif key == "split.tensors.count" and len(headers) < count:
                    continue  # incomplete input, total is not yet known
                elif meta[key] != expected:
                    blockers.append(f"{name} 的 {key} 為 {meta[key]}，應為 {expected}")
        if h["version"] != first["version"]:
            blockers.append(f"{name} 的 GGUF 版本與首片不符")
        # Later shards normally have just the split.* fields.
        for key in ("general.architecture", "general.name", "general.type", "tokenizer.ggml.model"):
            if key in meta and key in first["meta"] and meta[key] != first["meta"][key]:
                blockers.append(f"{name} 的 {key} 與首片不符")


def check_destination(directory, out_dir, blockers):
    probe = directory
    try:
        while not probe.exists() and not probe.is_symlink() and probe != probe.parent:
            probe = probe.parent
        if not probe.is_dir():
            blockers.append(f"目的地或上層路徑不是目錄 {probe}")
            return None
        if out_dir and directory.is_dir() and any(p.suffix.lower() == ".safetensors" for p in directory.iterdir()):
            blockers.append("輸出目錄已有 safetensors 檔，不覆蓋")
        return shutil.disk_usage(probe).free
    except OSError as exc:
        blockers.append(f"無法檢查目的地 {directory}，{exc}")
        return None


def analyse(path, out_dir=None):
    path = Path(path)
    blockers, warnings = [], []
    failure = {"source": str(path), "ok": False, "conversion_verified": False,
               "blockers": blockers, "warnings": warnings}
    try:
        files, missing = shard_paths(path)
    except (GGUFError, OSError) as exc:
        blockers.append(str(exc))
        return failure
    for name in missing:
        blockers.append(f"缺少分片 {name}")
    headers = []
    for f in files:
        try:
            headers.append(read_header(f))
        except (GGUFError, OSError) as exc:
            blockers.append(f"{f.name}: {exc}")
    if not headers:
        return failure

    meta = headers[0]["meta"]
    check_shards(headers, len(files) + len(missing), blockers)
    if meta.get("general.type", "model") != "model":
        blockers.append(f"general.type 為 {meta['general.type']}，只預檢完整模型")

    tensors, seen = [], set()
    for h in headers:
        next_offset = 0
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
                if next_offset is not None and t["offset"] != next_offset:
                    reason = "與前一張量重疊或順序錯誤" if t["offset"] < next_offset else "出現額外空隙"
                    blockers.append(f"{t['name']}: 位移 {t['offset']} 應為 {next_offset}（{reason}）")
                if start + nbytes > h["size"]:
                    blockers.append(f"{t['name']}: 資料超出檔尾（{Path(h['path']).name} 可能被截斷）")
            next_offset = None if nbytes is None else t["offset"] + nbytes + (-nbytes % h["alignment"])
            t["bytes"] = nbytes
            tensors.append(t)

    # Only complete source layouts can yield a total. Architecture and
    # tokenizer blockers below do not change the byte counts.
    complete = not blockers
    arch = meta.get("general.architecture")
    model_type = ARCH_TO_MODEL_TYPE.get(arch)
    if arch is None:
        blockers.append("缺少 general.architecture")
    elif model_type is None:
        blockers.append(f"架構 {arch} 尚未確認對應的 Lunamica 載入器")

    vocab = meta.get("tokenizer.ggml.tokens", {}).get("array_len")
    if not vocab:
        blockers.append("缺少或空白詞表 tokenizer.ggml.tokens")
    for key in ("tokenizer.ggml.scores", "tokenizer.ggml.token_type"):
        if key in meta and meta[key]["array_len"] != vocab:
            blockers.append(f"{key} 長度與詞表不符")
    tok_model = meta.get("tokenizer.ggml.model")
    if not tok_model:
        blockers.append("缺少 tokenizer.ggml.model")
    elif tok_model != "gpt2":
        warnings.append(f"分詞器 {tok_model} 需另行核對")
    elif not meta.get("tokenizer.ggml.merges", {}).get("array_len"):
        blockers.append("BPE 分詞器缺少有效的 tokenizer.ggml.merges")
    special = {k.rsplit(".", 1)[-1]: v for k, v in meta.items() if is_token_id(k)}
    for key, value in special.items():
        if vocab and value >= vocab:
            blockers.append(f"tokenizer.ggml.{key} 的值 {value} 超出詞表範圍")
    if "eos_token_id" not in special:
        warnings.append("沒有 eos_token_id，生成可能停不下來")
    if not meta.get("tokenizer.chat_template"):
        warnings.append("沒有內嵌聊天模板，需另外提供")

    formats = defaultdict(Counter)
    unknown_sizes = set()
    out_bytes = peak = max_output = 0
    peak_tensor = None
    for t in tensors:
        route, size = target_layout(t)
        if t["bytes"] is None:
            unknown_sizes.add(t["type"])
        formats[t["type"]][route] += t["bytes"] or 0
        if size is None:
            complete = False
            if t["bytes"] is not None:
                reason = "量化矩陣列寬不是 64 的倍數" if GGML_TYPES[t["type_id"]][1] > 1 else "無目標格式"
                blockers.append(f"{t['name']} ({t['type']}) {reason}")
            continue
        out_bytes += size
        max_output = max(max_output, size)
        working_set = math.prod(t["shape"]) * 4 + size
        if working_set > peak:
            peak, peak_tensor = working_set, t["name"]
    paths = {}
    for name, routes in formats.items():
        kind = next(iter(routes)) if len(routes) == 1 else "mixed"
        paths[name] = {
            "path": kind, "note": "、".join(ROUTES[k] for k in routes),
            "bytes": None if name in unknown_sizes else sum(routes.values()),
            "lossy_bytes": sum(n for k, n in routes.items() if k not in ("copy", "unsupported")),
        }
    lossy = sum(v["lossy_bytes"] for v in paths.values())
    if lossy:
        warnings.append(f"估計 {lossy / 2**30:.2f} GiB 來源張量涉及有損轉換")

    largest = max(tensors, key=lambda t: math.prod(t["shape"]), default=None)
    report_dir = Path(out_dir) if out_dir else path.parent
    free = check_destination(report_dir, out_dir, blockers)
    need = out_bytes + max_output if complete else None
    if need is not None and free is not None and free < need:
        blockers.append(f"目的地剩 {free / 2**30:.1f} GiB，估計需要 {need / 2**30:.1f} GiB")

    return {
        "source": str(path),
        "ok": not blockers,
        "conversion_verified": False,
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
        "chat_template": bool(meta.get("tokenizer.chat_template")),
        "estimate": {
            "output_bytes": out_bytes if complete else None,
            "required_disk_bytes": need,
            "peak_ram_bytes": peak if complete else None,
            "peak_tensor": peak_tensor if complete else None,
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
            f"架構 {report['architecture']}，候選 model_type {report['lunamica_model_type'] or '未確認'}，GGUF v{report['gguf_version']}",
            f"分片 {len(report['shards'])} 個，共 {gib(report['source_bytes'])}，張量 {report['tensor_count']} 個",
            f"詞表 {report['vocab_size']}（{report['tokenizer']}），特殊 token {report['special_tokens']}，模板 {'有' if report['chat_template'] else '無'}",
            "格式：",
        ]
        for name, v in sorted(report["formats"].items(), key=lambda kv: -(kv[1]["bytes"] or 0)):
            lines.append(f"  {name:8} {gib(v['bytes']):>11}  {v['path']:7} {v['note']}")
        lines.append(f"估計產物 {gib(e['output_bytes'])}，峰值 RAM 約 {gib(e['peak_ram_bytes'])}（{e['peak_tensor'] or '?'}），"
                     f"需要磁碟 {gib(e['required_disk_bytes'])}，剩餘空間 {gib(e['free_bytes'])}")
    for w in report["warnings"]:
        lines.append(f"注意：{w}")
    for b in report["blockers"]:
        lines.append(f"阻擋原因　{b}")
    lines.append("預檢通過，尚未驗證轉換或載入，未寫入任何檔案" if report["ok"] else "預檢未通過，未寫入任何檔案")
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
