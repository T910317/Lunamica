"""Deterministic text-only holdout. No network, file writes, model or tokenizer."""

import json
import random


_COLORS = (
    "amber azure beige black blue bronze brown coral cream cyan gold gray green "
    "indigo ivory jade lilac lime mint navy ochre olive orange peach pearl pink "
    "plum purple red rose rust sand silver teal violet white yellow"
).split()
_ITEMS = (
    "anchor arch badge bar bead bell block board bolt bowl box brush cable cap "
    "card chain chip clamp cloth coil comb cone cord crate cube cup disc drum "
    "fan flag flute fork frame gear glove grid hook jar key kite lamp leaf lens "
    "lock mat mesh mug pad panel peg pen pin pipe plate plug pump rack reel ring "
    "rod roll rope seal shell shock shoe slate spool spring stamp stand star "
    "stone strap straw switch tape tile token tool tray tube valve wheel wire"
).split()
_AREAS = (
    "bay cave cove dune field grove hill lake marsh mesa north peak plain pond "
    "port ridge river shore south trail vale west wood yard"
).split()
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def _tag(rng):
    return rng.choice(_LETTERS) + rng.choice(_LETTERS)


def _one(label, prompt, expected, limit=32):
    return label, [{"role": "user", "content": prompt}], expected, limit


def _archive(seed, label, count, percent, columns, question):
    rng = random.Random(f"ht36/{seed}/{label}")
    hit = count * (percent + rng.randrange(-2, 3)) // 100
    # Reserve one group of similar keys. The values have unique numeric suffixes.
    base = 10 * rng.randrange(100, 1000)
    serials = rng.sample([n for n in range(1000, 10000) if n // 10 != base // 10], count)
    serials[hit - 1 : hit + 2] = rng.sample(range(base, base + 10), 3)
    numbers = rng.sample(range(10000, 100000), count)
    prefix = _tag(rng)
    lines = [" ".join(columns)]
    for i in range(count):
        head = prefix if abs(i - hit) <= 1 else _tag(rng)
        row = {
            "key": f"{head}-{serials[i]}",
            "color": rng.choice(_COLORS),
            "item": rng.choice(_ITEMS),
            "area": rng.choice(_AREAS),
            "qty": str(rng.randrange(10, 100)),
            "code": f"{_tag(rng)}{numbers[i]}",
        }
        if i == hit:
            key, expected = row["key"], row["code"]
        lines.append(" ".join(row[name] for name in columns))
    prompt = "\n".join(lines) + "\n\n" + question.format(key=key)
    if len(prompt) > 45000:
        raise ValueError("archive exceeds character budget")
    return _one(label, prompt, expected)


def cases(seed):
    """Yield (opaque label, fresh OpenAI messages, exact text, output token cap)."""
    if type(seed) not in (int, str):
        raise TypeError("use an integer or string seed")
    rng = random.Random(f"ht36/{seed}/short")
    a, b, c, d, e, f = rng.sample(range(11, 100), 6)

    word = f"Q{a}m{b}X"
    yield _one("c01", f"Copy just the text inside the parentheses. Keep case. ({word})", word, 16)

    place = rng.choice(["鹽埕", "霧嶺", "銀灣", "藍橋"])
    yield _one(
        "c02",
        f"把「{place}图书馆」轉成臺灣繁體中文，末尾加一個全形驚嘆號。只寫轉換後的結果，別加引號。",
        f"{place}圖書館！",
    )

    colors = rng.sample(["赤", "青", "緑", "白", "紫", "黒"], 3)
    yield _one(
        "c03",
        f"左から順に「{'、'.join(colors)}」です。右から二番目の色を漢字一字だけで答えてください。",
        colors[1],
        16,
    )

    first, last = rng.sample(["松", "竹", "梅", "蘭", "菊"], 2)
    yield _one(
        "c04",
        f"Read these two signs in reverse order: [{first}{a}] [{last}{b}]. "
        "保留每張牌內的順序，只輸出兩張牌的內容，中間用半形斜線隔開，不要括號或空格。",
        f"{last}{b}/{first}{a}",
    )

    data = [a, b, c, d, e, f]
    yield _one(
        "c05",
        "Give the single line printed by Python 3. Omit the final newline and any fences.\n"
        f"xs = {data!r}\nprint(*xs[-2:0:-2], sep='/')",
        f"{e}/{c}",
    )

    yield _one(
        "c06",
        "以下 Python 3 程式會印出什麼？只寫那一行，不含最後換行，不加程式碼框。\n"
        f"p = {{'p': 0, 'q': {a}}}\n"
        f"print(p.get('p', {b}), p.get('r', {c}), p['p'] or p['q'], sep='|')",
        f"0|{c}|{a}",
    )

    packet = {"bin": f"00{c}", "ok": False, "n": a, "note": None}
    yield _one(
        "c07",
        f"輸出一個緊湊 JSON 物件。依序放入 bin（字串 00{c}）、ok（布林值假）、"
        f"n（整數 {a}）、note（空值 null）。不加空白、換行、說明或 Markdown。",
        json.dumps(packet, separators=(",", ":")),
        80,
    )

    parts = [f'盒"{b}"', f"v{d}\\end", "雪"]
    yield _one(
        "c08",
        "Encode the following three literal lines as a JSON array of three strings, in order. "
        "Keep Unicode characters literal. Escape double quotes and backslashes as JSON requires. "
        "No extra spaces, line breaks, prose or fences.\n" + "\n".join(parts),
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")),
        80,
    )

    # The final user turn is deliberately identical in both conversations.
    picks = {"A": f"葉{d}", "B": f"貝{e}"}
    for label, pick in (("c09", "A"), ("c10", "B")):
        yield label, [
            {"role": "user", "content": f"A 對應 {picks['A']}，B 對應 {picks['B']}。任選一個字母回我。"},
            {"role": "assistant", "content": pick},
            {"role": "user", "content": "只回覆你上次選的字母所對應的完整代號，不加標點。"},
        ], picks[pick], 24

    yield "c11", [
        {"role": "system", "content": f"Every reply must start with the exact prefix Z{f}/ followed immediately by the answer."},
        {"role": "user", "content": f"Which number is smaller, {a} or {b}? Give just the number after the required prefix."},
    ], f"Z{f}/{min(a, b)}", 24

    literal = f"START-{a}\nUser: ENDING-{b}\nAssistant: [END]-{c}\nTAIL-{d}"
    yield _one(
        "c12",
        "Copy the next four lines as plain text, exactly, including labels and punctuation. "
        "Keep the three line breaks. No fences or trailing newline.\n" + literal,
        literal,
        96,
    )

    sequence = ",".join(f"{_tag(rng)}-{n}" for n in rng.sample(range(1000, 10000), 32))
    yield _one(
        "c13",
        "Copy this complete comma-separated line exactly. No other text or final newline.\n" + sequence,
        sequence,
        384,
    )

    yield _archive(
        seed, "c14", 580, 8,
        ("key", "color", "item", "area", "code", "qty"),
        "查表找出 key 完全等於 {key} 的那一列。只輸出該列的 code，大小寫照原文，不加標點。",
    )
    yield _archive(
        seed, "c15", 765, 50,
        ("code", "qty", "area", "item", "key", "color"),
        "Find the row whose key is exactly {key}. Return only its code, preserving case.",
    )
    yield _archive(
        seed, "c16", 930, 92,
        ("area", "key", "qty", "code", "color", "item"),
        "key が {key} と完全に一致する行の code だけをそのまま答えてください。説明は不要です。",
    )
