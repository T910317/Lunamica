"""Native Qwen4 required-tool probe for a dedicated loopback lab. No tool is executed."""
import argparse
import hashlib
import http.client
import json
import time


def unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def verify(raw, model, name, arguments, *, expect_error=False):
    """Check the native non-thinking stream, including the final frame and EOF."""
    try:
        frames = raw.replace(b"\r\n", b"\n").split(b"\n\n")
        if frames.pop() or frames.pop() != b"data: [DONE]":
            return False
        events = []
        for frame in frames:
            if frame == b": keep-alive":
                continue
            if not frame.startswith(b"data: ") or b"\n" in frame:
                return False
            events.append(json.loads(frame[6:], object_pairs_hook=unique))
        if expect_error:
            return events == [{"error": {
                "type": "server_error",
                "message": "Model did not generate a valid tool call for the requested tool_choice",
            }}]
        identity = events[0]["id"]
        if not identity or any(e["id"] != identity or e["model"] != model or "error" in e for e in events):
            return False
        usage = events.pop()
        if usage["choices"] != [] or any(type(usage["usage"][k]) is not int or usage["usage"][k] <= 0
                                        for k in ("prompt_tokens", "completion_tokens")):
            return False
        calls = []
        for i, event in enumerate(events):
            row, = event["choices"]
            delta = row["delta"]
            final = i == len(events) - 1
            if ("usage" in event or row["index"] != 0 or
                    row["finish_reason"] != ("tool_calls" if final else None)):
                return False
            if final:
                if delta:
                    return False
            elif delta == {"role": "assistant"} and i == 0:
                continue
            elif delta.keys() == {"tool_calls"}:
                call, = delta["tool_calls"]
                calls.append(call)
            else:
                return False
        call, = calls
        fn = call["function"]
        actual = json.loads(fn["arguments"], object_pairs_hook=unique)
        return bool(call["id"] and call["type"] == "function" and call["index"] == 0 and
                    fn["name"] == name and json.dumps(actual, sort_keys=True, allow_nan=False) ==
                    json.dumps(arguments, sort_keys=True, allow_nan=False))
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        return False


def cases(model):
    for i, (prompt, fn, desc, fields, values) in enumerate([
        ("室內 21 度。只回覆「好」。", "get_room", "讀取教室", {}, {}),
        ("查詢攝影相關書籍，最多七本，限目前可借。", "list_titles", "查詢館藏",
         {"keyword": "string", "limit": "integer", "available_only": "boolean"},
         {"keyword": "攝影", "limit": 7, "available_only": True}),
    ]):
        schema = dict(type="object", properties={k: dict(type=v) for k, v in fields.items()},
                      required=list(fields), additionalProperties=False)
        tool = dict(type="function", function=dict(name=fn, description=desc, parameters=schema))
        for mode in ("required", {"type": "function", "function": {"name": fn}}):
            for cap in (2, 192):
                body = dict(model=model, messages=[dict(role="system", content="依需求作答。"),
                                                   dict(role="user", content=prompt)],
                            tools=[tool], tool_choice=mode, stream=True, stream_options=dict(include_usage=True),
                            reasoning_effort="none", temperature=0, presence_penalty=0, seed=12313 + i, max_tokens=cap)
                yield body, fn, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-isolated", required=True, action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    failures = 0
    for index, (request, name, values) in enumerate(cases(args.model)):
        body = json.dumps(request, ensure_ascii=False, sort_keys=True).encode()
        row = dict(index=index, sha256=hashlib.sha256(body).hexdigest(), ok=False)
        client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=45)
        started = time.monotonic()
        try:
            client.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = client.getresponse()
            raw = response.read()
            row.update(status=response.status, stream=raw.decode("utf-8"))
            row["ok"] = (response.status == 200 and
                         response.headers.get_content_type() == "text/event-stream" and
                         verify(raw, args.model, name, values, expect_error=request["max_tokens"] == 2))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            row["exception"] = type(exc).__name__
        finally:
            client.close()
        failures += int(not row["ok"])
        row["elapsed_s"] = round(time.monotonic() - started, 4)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
