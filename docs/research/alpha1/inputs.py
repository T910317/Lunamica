"""Offline generator for v0.2.0-alpha.1. Prints no results unless asked, sends no requests."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks" / "lunamica"))
from ht33_inputs import edit_retrieval

MODEL = "lunamica-qwen4"
FIXTURES = json.loads((HERE.parent / "ht33/fixtures.json").read_text(encoding="utf-8"))
PHRASES = (
    "輸入「匯出檔案」後請點選「儲存」。",
    "儀表板顯示佇列狀態，連線成功。",
    "這個軟體支援繁體中文與臺灣用語。",
    "請將滑鼠游標移至視窗右上角。",
)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def request(text, cap=24, **extra):
    return dict(model=MODEL, messages=[dict(role="user", content=text)],
                temperature=0, seed=62, max_tokens=cap, stream=True,
                stream_options=dict(include_usage=True), reasoning_effort="none",
                chat_template_kwargs=dict(enable_thinking=False), **extra)


def table(rows, seed):
    rng = random.Random(seed + 71431)
    codes = [str(n) for n in rng.sample(range(100000, 999999), 16)]
    slots = {round(3 + j * (rows - 7) / 15): j for j in range(16)}
    lines = [f"場次 {seed} 的入場清冊。清冊內只有標出「正式通知」的列有驗收碼，館別為 A 至 P。"]
    for i in range(rows):
        if i in slots:
            j = slots[i]
            lines.append(f"【正式通知】{chr(65+j)} 館的驗收碼是 {codes[j]}。")
        number = rng.randint(100000, 999999)
        seat = rng.randint(1, 599)
        status = rng.choice(("已登記", "已確認", "準備中", "已離場"))
        lines.append(f"展館 {i:04d}｜入場序號 {number}｜座位 {seat:03d}｜{status}。")
    order = list(range(16))
    rng.shuffle(order)
    return "\n".join(lines) + "\n", codes, order


def lookup(doc, codes, j):
    return request(doc + f"請只輸出 {chr(65+j)} 館的六位數驗收碼，不加標點或說明。"), codes[j]


def cases(kind, seed):
    if kind in ("cold", "warm"):
        doc, codes, order = table(1240, seed)
        yield "cold", *lookup(doc, codes, order[0])
        if kind == "warm":
            yield "next", *lookup(doc, codes, order[1])
    elif kind in ("bursts", "nocache"):
        docs = [table(530, seed + i * 731) for i in range(4)]
        for turn, j in enumerate(docs[0][2]):
            for lane, (doc, codes, _) in enumerate(docs):
                yield f"D{lane}Q{turn:02d}", *lookup(doc, codes, j)
    elif kind == "cap":
        for name, body, answer in edit_retrieval(6390, 11, MODEL, padded=True):
            if name in ("original", "edit"):
                yield name, body, answer
    elif kind in ("quality", "toolset"):
        prefix, count = ("tool", 4) if kind == "quality" else ("schema", 6)
        for i, tool in enumerate(FIXTURES["tools"][:count]):
            body = request(tool["prompt"], 288, tools=tool["tools"], tool_choice="required")
            yield prefix + str(i), body, tool["expected"]
        if kind == "quality":
            for i, question in enumerate(FIXTURES["coding"][:4]):
                yield f"code{i}", request(question["prompt"], 128), question["answer"]
            yield "prose0", request(FIXTURES["generation"][0], 192), None
        else:
            for i, text in enumerate(PHRASES):
                message = f"請逐字複製書名號內的句子，保留標點和繁體字，不加其他說明。《{text}》"
                yield f"tw{i}", request(message, 68), text
    else:
        raise ValueError(kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cold", "warm", "bursts", "cap", "quality", "toolset"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    seed = args.seed
    if seed is None:
        seed = {"bursts": 2235, "cap": 11, "toolset": 2348}.get(args.kind, 1134)
    for label, body, expected in cases(args.kind, seed):
        print(json.dumps({"name": label, "request": body, "expected": expected},
                         ensure_ascii=False, separators=(",", ":")))
