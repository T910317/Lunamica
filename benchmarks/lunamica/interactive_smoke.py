"""Single HT05 replay on the dedicated Qwen4 lab server. Python 3.10+.

Use a fresh, idle, non-speculative process with disk cache off, v5b,
MM_NIGHT_TRACE, LUNAMICA_REPEAT_YIELD, LUNAMICA_LATE_SHORT8 and
LUNAMICA_INTERACTIVE enabled. Redirect its stderr to a dedicated file.
python3 -B interactive_smoke.py --confirm-isolated --engine-log engine.log > run.json
All *_s times are offsets from the same monotonic clock, except wall_s (duration).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import re
import threading
import time

MODEL = "max/qwen4-lab"
LONG = "展覽入場券號碼為 735926。以下為色票。" + " blue" * 11264 + "\n答案僅限入場券的六個數字。"
CHAT = "請用繁體中文寫一篇約四百字的散文，描寫雨停後陶藝教室裡的聲音與氣味。只寫正文。"
RECOVERY = "這張票的票號是 258741。請直接抄錄六個數字，不加任何說明。"
START = time.monotonic()


def now():
    return time.monotonic() - START


def body(text, limit):
    return json.dumps(dict(
        model=MODEL, messages=[dict(role="user", content=text)], max_tokens=limit,
        stream=True, stream_options=dict(include_usage=True), seed=62, temperature=0,
        reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False),
    ), sort_keys=True).encode()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_stream(row):
    """Validate Lunamica's one-line SSE frames, including everything after DONE."""
    row.update(reply="", content_s=[], ping_s=[], done_s=[])
    pending = False
    for at, line in row["lines"]:
        if not line:
            pending = False
            continue
        require(not pending, "missing SSE frame separator")
        pending = True
        if line == "data: [DONE]":
            row["done_s"].append(at)
            require("usage" in row, "DONE before usage")
            continue
        require(not row["done_s"], "frame after DONE")
        if line == ": keep-alive":
            row["ping_s"].append(at)
            continue
        require(line.startswith("data: "), "unexpected SSE frame")
        event = json.loads(line[6:])
        require("error" not in event and event["model"] == MODEL, "error or wrong model")
        require(event["id"] and row.setdefault("id", event["id"]) == event["id"], "stream ID changed")
        if "usage" in event:
            require(event["choices"] == [] and "finish" in row and "usage" not in row, "usage order")
            row["usage"] = event["usage"]
            continue
        choice, = event["choices"]
        delta = choice["delta"]
        require("finish" not in row and choice["index"] == 0, "unexpected choice")
        require(delta.keys() <= {"role", "content"}, "unexpected non-text output")
        if delta.get("content"):
            row["content_s"].append(at)
            row.setdefault("first_s", at)
            row["last_s"] = at
            row["reply"] += delta["content"]
        if choice["finish_reason"] is not None:
            row["finish"] = choice["finish_reason"]
    require(not pending and len(row["done_s"]) == 1, "expected a single complete DONE")
    require(row["finish"] == "stop" and row["reply"].strip(), "incomplete reply")
    u = row["usage"]
    row.update(n=u["prompt_tokens"], gen=u["completion_tokens"],
               cached=u["prompt_tokens_details"]["cached_tokens"])
    require(all(type(row[k]) is int for k in ("n", "gen", "cached"))
            and 0 <= row["cached"] <= row["n"] and row["gen"] > 0, "invalid usage")


def request(payload=None, ready=None):
    conn = http.client.HTTPConnection("127.0.0.1", 52942, timeout=60)
    row = dict(start_s=now(), ok=False)
    try:
        if payload is None:
            conn.request("GET", "/v1/models")
        else:
            row["bodyhash"] = hashlib.sha256(payload).hexdigest()
            conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            row.update(status=response.status, headers_s=now())
            if (payload is None or response.status != 200
                    or response.headers.get_content_type() != "text/event-stream"):
                row["raw"] = response.read().decode(errors="backslashreplace")
                require(payload is None and response.status == 200, "unexpected HTTP response")
                require([m["id"] for m in json.loads(row["raw"])["data"]] == [MODEL], "wrong lab alias")
            else:
                if ready is not None:
                    ready.set()  # HT05 sends headers under the inference lock before long prefill.
                row["lines"] = []
                for line in response:
                    row["lines"].append((now(), line.decode("utf-8").rstrip("\r\n")))
                    require(now() - row["start_s"] < 240, "stream deadline exceeded")
                parse_stream(row)
            row["ok"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()
        row["end_s"] = now()
        row["wall_s"] = row["end_s"] - row["start_s"]
    return row


def check_trace(trace, host, guest):
    """Require exactly one handoff and two exact RAM restores without replay."""
    if len(trace) != 4:
        return False
    start, park, handoff, resume = trace
    match = re.fullmatch(r"\[interactive\] park gen=(\d+) pos=(\d+) saved=1", park)
    if not match or not handoff.startswith("[night-yield] "):
        return False
    gen, pos = map(int, match.groups())
    turn = json.loads(handoff.split(" ", 1)[1])
    return (
        start == f"[interactive] start prompt={guest['n']} limit=1500 tools=0 loan_us=2000000"
        and 0 < gen <= 112 and pos == guest["n"] + gen - 1
        and turn["prompt"] == host["n"] and turn["saved"] == turn["handed"] == 1
        and turn["aborted"] == 0 and turn["source"] == "ram"
        and 0 < turn["checkpoint"] == turn["resume"] < host["n"]
        and resume == f"[interactive] resume gen={gen} pos={pos} restored={pos} via=ram"
    )


def run(log, result):
    result["models"] = request()
    if not result["models"]["ok"]:
        return False
    chat = body(CHAT, 1500)
    control = result["control"] = request(chat)
    log.seek(0, 2)
    ready = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(request, body(LONG, 120), ready)
        guest = result["guest"] = request(chat) if ready.wait(10) else dict(ok=False, error="no host headers")
        host = result["host"] = future.result()
    result["recovery"] = recovery = request(body(RECOVERY, 32))
    trace = result["trace"] = [
        line.rstrip() for line in log if line.startswith(("[interactive]", "[night-yield]"))
    ]
    checks = result["checks"] = dict(recovery=recovery["ok"] and recovery["reply"] == "258741")
    if not all(row["ok"] for row in (control, host, guest)):
        return False
    # Ignore pings during guest prefill or an earlier gap in the prose.
    before = max((t for t in guest["content_s"] if t < host["first_s"]), default=host["first_s"])
    checks.update(
        long_answer=host["reply"] == "735926" and host["n"] - host["cached"] >= 10000,
        same=all(control[k] == guest[k] for k in ("bodyhash", "reply", "n", "gen")),
        length=0 < guest["n"] <= 512 and 112 < guest["gen"] <= 1500,
        order=(host["headers_s"] <= guest["start_s"] < guest["first_s"] < host["first_s"]
               < host["done_s"][0] < guest["last_s"] < guest["done_s"][0]),
        heartbeat=any(before < t < host["first_s"] for t in guest["ping_s"]),
        exact_ram=check_trace(trace, host, guest),
    )
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--confirm-isolated", action="store_true", required=True)
    parser.add_argument("--engine-log", required=True, help="dedicated server stderr file")
    args = parser.parse_args()
    result = dict(ok=False)
    try:
        with open(args.engine_log, encoding="utf-8", errors="replace") as log:
            result["ok"] = run(log, result)
    except Exception as exc:
        result["error"] = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
    print(json.dumps(result, ensure_ascii=False))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
