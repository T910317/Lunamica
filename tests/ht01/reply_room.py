"""Loopback Qwen4 reply budget tests with a generated two-layer model. No model download."""

import argparse
import http.client
import json
from pathlib import Path
import tempfile

from chat_prefix import HOST, MODEL, fixture, render, server


def check_reply_room(port, enabled):
    def send(n, limit=1, *, raw=False, streaming=False, alternate=False):
        payload = dict(model=MODEL, stream=streaming, temperature=0, reasoning_effort="none",
                       chat_template_kwargs={"enable_thinking": False})
        if limit is not None:
            payload["max_completion_tokens" if alternate else "max_tokens"] = limit
        if raw:
            route = "/v1/completions"
            payload["prompt"] = [65] * n
        else:
            route = "/v1/chat/completions"
            msgs = [{"role": "system", "content": "fixture"}, {"role": "user", "content": ""}]
            msgs[1]["content"] = "x" * (n - len(render(msgs)))
            assert len(render(msgs)) == n
            payload["messages"] = msgs
        conn = http.client.HTTPConnection(HOST, port, timeout=60)
        try:
            conn.request("POST", route, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            data = reply.read()
            code = reply.status
        finally:
            conn.close()
        expected = 400 if n > 4096 or (n == 4096 and enabled and limit != 0) else 200
        assert code == expected, (n, limit, raw, streaming, alternate, code, data[:200])
        value = json.loads(data)
        if code == 400:
            msg = value["error"]["message"]
            assert str(n) in msg and "4096" in msg
            assert ("no room" in msg) == (n == 4096)
        else:
            usage = value["usage"]
            assert usage["prompt_tokens"] == n, usage
            assert usage["completion_tokens"] == min(limit, 4096 - n), usage
        return code

    for raw in (False, True):
        send(4097, raw=raw)
        send(4096, raw=raw)
        if enabled:
            send(4096, raw=raw, streaming=True)
            send(4096, raw=raw, alternate=True)
            send(4096, limit=None, raw=raw)
        send(4096, limit=0, raw=raw)
        send(4095, limit=3, raw=raw)
        send(128, raw=raw)
    print("PASS 4095/4096/4097 prompt, zero output, recovery, chat and raw, guard", enabled)


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    exe = parser.parse_args().launcher.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="reply-room-") as tmp:
        base = Path(tmp)
        model = base / "model"
        fixture(model)
        for enabled in (False, True):
            server(exe, model, base / str(enabled), enabled, probe=check_reply_room,
                   require_reply_room=enabled)


if __name__ == "__main__":
    main()
