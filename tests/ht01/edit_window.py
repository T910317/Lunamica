"""Loopback test for text edits using the final 64 tokens of a 16K synthetic Qwen4 context.

The sparse two-layer fixture produces 'A'. Only the KV and HTTP paths are being tested.
"""
import argparse
import http.client
import json
from pathlib import Path
import re
import tempfile

from chat_prefix import HOST, MODEL, fixture, render, server, shared_length


def exercise(port, _):
    outputs, history, hits = {}, [], {}

    def ask(tag, tail="q", start="a", last="A", guest=False):
        budget = 6 if guest else 20
        payload = dict(model=MODEL, temperature=0, stream=False, max_tokens=budget,
                       reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
        if guest:
            payload["prompt"] = [66] * 39 + [10]
            path = "/v1/completions"
        else:
            path = "/v1/chat/completions"
            msgs = [{"role": "system", "content": "test-system"},
                    {"role": "user", "content": ""}, {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": tail * 13}]
            length = 16320 - len(render(msgs))
            msgs[1]["content"] = start + "w" * (length - 122) + last + "m" * 120
            prompt = render(msgs)
            assert len(prompt) == 16320
            payload["messages"] = msgs
        conn = http.client.HTTPConnection(HOST, port, timeout=90)
        try:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            response = conn.getresponse()
            item = json.loads(response.read())
            assert response.status == 200, (tag, response.status, str(item)[:150])
        finally:
            conn.close()
        usage = item["usage"]
        assert usage["prompt_tokens"] == (40 if guest else 16320)
        assert usage["completion_tokens"] == budget
        choice = item["choices"][0]
        outputs[tag] = choice["text"] if guest else choice["message"]["content"]
        assert outputs[tag] == "A" * budget, (tag, repr(outputs[tag]))
        if not guest:
            hit = usage["prompt_tokens_details"]["cached_tokens"]
            limit = max((shared_length(x, prompt) for x in history), default=0)
            assert 0 <= hit <= limit and hit < len(prompt), (tag, hit, limit)
            history.append(prompt)
            hits[tag] = hit
            print(tag, hit, flush=True)

    ask("cold")
    ask("guest", guest=True)
    ask("edit", last="B")
    ask("repeat", last="B")
    ask("branch", last="B", tail="r")
    ask("back")
    ask("early", start="o")
    return outputs, hits


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    args = parser.parse_args()
    exe = args.launcher.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="edit-slot-") as tmp:
        root = Path(tmp)
        model = root / "model"
        fixture(model)
        config = model / "config.json"
        cfg = json.loads(config.read_text())
        cfg["max_position_embeddings"] = 16384
        config.write_text(json.dumps(cfg))
        baseline = None
        for enabled in (False, True):
            home = root / str(enabled)
            answers, hits = server(exe, model, home, True, probe=exercise, edit_window=enabled)
            log = (home / "server.log").read_text(errors="replace")
            saved = re.findall(r"\[edit-prefix\] checkpoint=(\d+) branch=(\d+) saved=1", log)
            if not enabled:
                assert not saved
                baseline = answers
                continue
            assert answers == baseline and saved, hits
            edit, branch = map(int, saved[0])
            assert hits["edit"] == hits["back"] == edit and edit >= 8192, hits
            assert hits["repeat"] >= branch and hits["branch"] == branch, hits
            assert hits["cold"] == hits["early"] == 0, hits
            print("PASS independent edit, interleaved guest, retained history, cold edit and output parity")


if __name__ == "__main__":
    main()
