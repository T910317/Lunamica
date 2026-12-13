"""Metal: python3 -B tests/ht01/prose.py build/lunamica

Keep one model loaded. A has logit 1, 7 has logit 0.75. A mistaken
first-token fast path, stale adjustment, or ignored setting changes the reply.
"""
import http.client
import json
from pathlib import Path
import struct
import sys
import tempfile
import chat_prefix as fixture


def competing_digit(path):
    fixture.fixture(path)
    groups = fixture.mm.HIDDEN // 64
    with (path / "model.safetensors").open("r+b") as f:
        n, = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(n))
        for key, value in (("model.embed_tokens", 1), ("lm_head", 0.75 / fixture.mm.HIDDEN)):
            first = meta[key + ".biases"]["data_offsets"][0]
            f.seek(8 + n + first + 2 * ord("7") * groups)
            f.write(fixture.mm.bf16(value) * groups)


def exercise(port, _):
    def one(label, expected, **changes):
        obj = dict(model=fixture.MODEL, messages=[dict(role="user", content="one")],
                   max_tokens=3, temperature=0, presence_penalty=0, reasoning_effort="none",
                   chat_template_kwargs={"enable_thinking": False})
        obj.update(changes)
        c = http.client.HTTPConnection(fixture.HOST, port, timeout=20)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(obj),
                      {"Content-Type": "application/json", "Connection": "close"})
            r = c.getresponse()
            raw = r.read()
            if expected is None:
                assert r.status == 400, (label, r.status)
            else:
                assert r.status == 200, (label, r.status)
                if obj.get("stream"):
                    chunks = [s[5:].strip() for s in raw.splitlines() if s.startswith(b"data:")]
                    assert chunks.pop() == b"[DONE]"
                    text = "".join(choice["delta"].get("content") or "" for s in chunks
                                   for choice in json.loads(s)["choices"])
                else:
                    text = json.loads(raw)["choices"][0]["message"]["content"]
                assert text == expected, (label, text, expected)
            print("PASS", label)
        finally:
            c.close()

    mode = {"latin_penalty": 4}
    one("before", "AAA")
    one("adjusted-greedy", "777", lunamica_prose=mode)
    one("zero", "AAA", lunamica_prose={"latin_penalty": 0})
    one("preserve", "AAA", lunamica_prose={**mode, "keep": ["A-17"]})
    one("schema-final", "AAA", lunamica_prose={**mode, "schema_keep": ["K"]*127 + ["A"]})
    one("schema-limit", "AAA", lunamica_prose={**mode, "schema_keep": ["A"*32]*128})
    one("schema-no-exemption", "777", lunamica_prose={**mode, "schema_keep": ["K"]*128})
    for i, bad in enumerate(({"schema_keep": ["A"]*129},
                             {"schema_keep": ["A"*32]*127 + ["A"*33]},
                             {"schema_keep": ["漢"*22]}, {"schema_keep": [""]},
                             {"schema_keep": ["A"], "keep": ["B"]},
                             {"schema_keep": True}, {"schema_keep": [True]})):
        one("schema-invalid-" + str(i), None, lunamica_prose={**mode, **bad})
    one("stream", "777", stream=True, lunamica_prose=mode, temperature=0.6, top_k=1)
    one("after", "AAA")
    for i, bad in enumerate((None, 1, {}, {"latin_penalty": -1}, {"latin_penalty": 21},
                             {"latin_penalty": True}, {**mode, "keep": [1]},
                             {**mode, "keep": ["A"*65]}, {**mode, "keep": ["K"]*65},
                             {**mode, "unknown": 1})):
        one("invalid-" + str(i), None, lunamica_prose=bad)
    for name, value in (("tools", []), ("response_format", {"type": "json_object"}),
                        ("tool_choice", "none")):
        one(name, None, lunamica_prose=mode, **{name: value})
    one("thinking", None, lunamica_prose=mode, reasoning_effort="high",
        chat_template_kwargs={"enable_thinking": True})
    call = dict(id="call_fixture", type="function", function=dict(name="lookup", arguments="{}"))
    history = [dict(role="user", content="ask"),
               dict(role="assistant", content=None, tool_calls=[call]),
               dict(role="tool", tool_call_id=call["id"], content="done"),
               dict(role="user", content="end")]
    one("prior-tools", None, lunamica_prose=mode, messages=history)
    one("recovery", "AAA")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="lmc-prose-") as tmp:
        root = Path(tmp)
        competing_digit(root / "model")
        fixture.server(Path(sys.argv[1]).resolve(strict=True), root / "model", root / "test", False,
                       probe=exercise)
