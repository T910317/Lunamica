"""Generate the HT33 retrieval bodies and answer key offline. No HTTP client or model."""

import argparse
import copy
import json
import random


def retrieval(rows, trial, model="max/qwen4-lab"):
    if not 13 <= rows <= 9999 or not model:
        raise ValueError("expected distinct notification positions and a model name")
    rng = random.Random(775 + trial + rows)
    codes = [str(x) for x in rng.sample(range(100000, 999999), 3)]
    notices = dict(zip((2, rows // 2, rows - 4), zip("北中南", codes)))
    lines = [f"展覽檔案 {rows + trial}。表格僅供查閱，只有三則「通知」有效。"]
    for index in range(rows):
        if index in notices:
            region, code = notices[index]
            lines.append(f"通知：{region}區驗收碼為{code}。")
        serial = rng.randint(100000, 999999)
        seat = rng.randint(1, 599)
        status = rng.choice(("已登記", "已確認", "準備中", "已離場"))
        lines.append(f"展館 {index:04d}｜入場序號 {serial:06d}｜座位 {seat:03d}｜{status}。")

    history = [
        {"role": "system", "content": f"場次 {rows}-{trial}，按通知內容逐字回答。"},
        {"role": "user", "content": "\n".join(lines)},
        {"role": "assistant", "content": "已收到全部通知。"},
    ]
    for name in ("cold", "again", "branch"):
        order = "南中北" if name == "branch" else "北中南"
        question = f"依{order}順序只回覆三個驗收碼，以半形 | 隔開，不要空格或解釋。"
        body = {
            "model": model, "temperature": 0, "seed": 62, "max_tokens": 64, "stream": True,
            "messages": [dict(message) for message in history] + [{"role": "user", "content": question}],
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            "stream_options": {"include_usage": True},
        }
        yield name, body, "|".join(reversed(codes) if name == "branch" else codes)


def edit_retrieval(rows, trial, model="max/qwen4-lab", padded=False):
    """Reconstruct the edit controls. Only use the calibrated padding on the original fixture."""
    if padded and (rows, trial) != (6390, 11):
        raise ValueError("the 192K boundary was measured on rows 6390, trial 11 only")
    cold, _, branch = retrieval(rows, trial, model)
    source = cold[2].split("|")
    edited = source.copy()

    def emit(name, indices=(), reverse=False, extra=0):
        body = copy.deepcopy((branch if reverse else cold)[1])
        text = body["messages"][1]["content"]
        for j in indices:
            prefix = f"通知：{'北中南'[j]}區驗收碼為"
            notice = prefix + source[j] + "。"
            if text.count(notice) != 1:
                raise ValueError("expected one notice per region")
            text = text.replace(notice, prefix + edited[j] + "。")
        body["messages"][1]["content"] = text + " delta" * ((3099 if padded else 0) + extra)
        answer = "|".join(reversed(edited) if reverse else edited)
        if extra:
            body["max_tokens"] = 1
            answer = answer[0]
        return name, body, answer

    yield emit("original")
    if padded:
        yield emit("oneMore", extra=63)
    for index in (2, 0):
        edited[index] = str((int(source[index]) - 100000 + 134827) % 900000 + 100000)
        if index == 2:
            yield emit("edit", (2,))
            yield emit("editRepeat", (2,))
            yield emit("editBranch", (2,), True)
        else:
            yield emit("earlyChange", (2, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(310, 550, 1250, 6390), required=True)
    parser.add_argument("--trial", type=int, required=True)
    ordinary = ("cold", "again", "branch")
    edits = ("original", "edit", "editRepeat", "editBranch", "earlyChange", "oneMore")
    parser.add_argument("--variant", choices=ordinary + edits, required=True)
    parser.add_argument("--padded", action="store_true", help="Use the calibrated 196544-token edit input")
    parser.add_argument("--model", default="max/qwen4-lab")
    parser.add_argument("--key", action="store_true", help="Only print the answer, never add it to the request")
    args = parser.parse_args()
    if args.variant == "oneMore" and not args.padded:
        parser.error("oneMore requires --padded")
    if args.padded and (args.variant in ordinary or (args.rows, args.trial) != (6390, 11)):
        parser.error("padding requires an edit variant, rows 6390 and trial 11")
    if args.variant in ordinary:
        bodies = retrieval(args.rows, args.trial, args.model)
    else:
        bodies = edit_retrieval(args.rows, args.trial, args.model, args.padded)
    for name, body, expected in bodies:
        if name == args.variant:
            print(expected if args.key else json.dumps(body, ensure_ascii=False))
            return


if __name__ == "__main__":
    main()
