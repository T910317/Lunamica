"""Generate the HT33 retrieval bodies and answer key offline. No HTTP client or model."""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(310, 1250, 6390), required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--variant", choices=("cold", "again", "branch"), required=True)
    parser.add_argument("--model", default="max/qwen4-lab")
    parser.add_argument("--key", action="store_true", help="Only print the answer, never add it to the request")
    args = parser.parse_args()
    for name, body, expected in retrieval(args.rows, args.trial, args.model):
        if name == args.variant:
            print(expected if args.key else json.dumps(body, ensure_ascii=False))
            return


if __name__ == "__main__":
    main()
