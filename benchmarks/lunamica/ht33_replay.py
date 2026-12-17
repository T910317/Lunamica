"""Reconstruct HT33 request bodies and verify their hashes. This utility cannot send them."""

import argparse
import hashlib
import json
from pathlib import Path

from ht33_inputs import edit_retrieval, retrieval
from ht33_report import require

DATA = Path(__file__).resolve().parents[2] / "docs/research/ht33"
FIXTURES_SHA256 = "9622fda6d7b04c3102a0f11d0b00fc45a27163f4d529682cd21a6d52f0fe8402"
TRIALS = {"paired": (41, 42, 43, 44), "candidate": (71, 72), "current": (91, 92)}


def body(text, limit, stream=True, system=None, **options):
    messages = [{"role": "user", "content": text}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    request = dict(model="max/qwen4-lab", temperature=0, seed=62, max_tokens=limit, stream=stream,
                   messages=messages, reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
    request.update(options)
    if stream:
        request["stream_options"] = {"include_usage": True}
    return request


def tool(q, mode, stream):
    return body(q["prompt"], 288, stream=stream, tools=q["tools"], tool_choice=mode)


def short(i):
    return body(f"請只回覆六位數字，不要加標點。{280917 + 19 * i}", 32, stream=False)


def curve(fixture, trial):
    """Two health checks surround the 30 recorded performance and quality cases."""
    yield "short437", short(437)
    for n in (310, 1250):
        for name, request, _ in retrieval(n, trial):
            yield f"{n}{name}", request
    for i, prompt in enumerate(fixture["generation"]):
        yield f"fixed{i}", body(prompt, 192)
    for i, row in enumerate(fixture["tools"]):
        for mode in ("required", "auto"):
            yield f"tool{i}{mode}", tool(row, mode, i % 2 == 0)
    for i, row in enumerate(fixture["assignments"]):
        yield f"zh{i}", body(row["prompt"], 96, stream=False, system=fixture["system"])
    for i, row in enumerate(fixture["coding"]):
        yield f"code{i}", body(row["prompt"], 96)
    yield "short438", short(438)


def edits(fixture, pair):
    n, t, mode = pair["rows"], pair["trial"], pair["scenario"]
    padded = mode in ("near", "complete", "fullbusy")
    tags = {key: request for key, request, _ in edit_retrieval(n, t, padded=padded)}
    branch = list(retrieval(n, t))[-1][1]
    if padded:
        branch["messages"][1]["content"] += " delta" * 3099
    yield "short601", short(601)
    if mode == "busy":
        yield "short602", short(602)
    yield "original", tags["original"]
    if mode in ("history", "guest", "churn"):
        yield "repeatFirst", tags["original"]
        yield "branchFirst", branch
    if pair["short_between"]:
        yield "short607", short(607)
        if pair["short_between"] == 7:
            for i in range(610, 616):
                yield f"short{i}", short(i)
    if mode == "near":
        yield "oneMore", tags["oneMore"]
    else:
        yield "edit", tags["edit"]
        if not (pair["implementation"] == "paging" and padded):
            yield "editRepeat", tags["editRepeat"]
            yield "editBranch", tags["editBranch"]
            yield "originalAgain", tags["original"]
            yield "previousQuestion", branch
        if mode in ("edit", "guest"):
            yield "earlyChange", tags["earlyChange"]
    yield "short603", short(603)
    yield "postTool", tool(fixture["tools"][t % 6], "required", True)


def digest(obj, compact=False):
    kwargs = dict(separators=(",", ":"), ensure_ascii=False) if compact else {}
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, **kwargs).encode()).hexdigest()


def rebuild(folder, series, number):
    """Use the same two serializers as the measurement exports."""
    require(series in (*TRIALS, "edits"), "unknown series")
    blob = (folder / "fixtures.json").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == FIXTURES_SHA256, "fixture digest")
    fixture = json.loads(blob)
    data = json.loads((folder / f"{series}.json").read_text(encoding="utf-8"))
    if series == "edits":
        require(1 <= number <= len(data["pairs"]), "unknown pair")
        p = data["pairs"][number - 1]
        requests = dict(edits(fixture, p))
        require(len(requests) == p["checked_requests"], "edit size")
        expected = [p[k]["request_sha256"] for k in ("off", "on")]
        observed = digest(requests)
    else:
        require(1 <= number <= len(TRIALS[series]), "unknown pair")
        requests = dict(curve(fixture, TRIALS[series][number - 1]))
        require(len(requests) == 32, "curve size")
        expected = [run["request"] for run in data["runs"] if run["trial"] == number]
        observed = digest({k: digest(r) for k, r in requests.items() if not k.startswith("short")}, compact=True)
    require(expected == [observed, observed], f"request mismatch {series} pair {number}")
    return requests, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=(*TRIALS, "edits"))
    parser.add_argument("pair", type=int, help="one-based pair number in the selected JSON file")
    parser.add_argument("--jsonl", action="store_true", help="emit only input bodies in replay order")
    args = parser.parse_args()
    requests, fingerprint = rebuild(DATA, args.series, args.pair)
    if args.jsonl:
        for request in requests.values():
            print(json.dumps(request, ensure_ascii=False))
    else:
        print(fingerprint, *requests)


if __name__ == "__main__":
    main()
