"""Malformed or truncated streams must not pass the live tool smoke test."""
import json
import unittest

from forced_tools import verify


def chunk(delta, finish=None):
    return dict(model="lab", id="x", choices=[dict(index=0, delta=delta, finish_reason=finish)])


def wire(*events):
    return b": keep-alive\n\n" + b"".join(
        b"data: " + (json.dumps(e).encode() if type(e) is dict else e) + b"\n\n" for e in events)


class ForcedTools(unittest.TestCase):
    def setUp(self):
        self.call = chunk(dict(tool_calls=[dict(index=0, id="abc", type="function",
                                               function=dict(name="read", arguments='{"ok":true}'))]))
        self.end = chunk({}, "tool_calls")
        self.usage = dict(model="lab", id="x", choices=[], usage=dict(prompt_tokens=40, completion_tokens=16))
        self.terminal = b"[DONE]"

    def valid(self, *events):
        return verify(wire(*events), "lab", "read", {"ok": True})

    def test_complete(self):
        self.assertTrue(self.valid(chunk({"role": "assistant"}), self.call, self.end, self.usage, self.terminal))
        self.assertFalse(self.valid(self.call, self.end, self.usage))
        for extra in (chunk({"content": "A"}), self.end, self.call, self.terminal,
                      dict(self.call, id="other"), chunk({"reasoning_content": "unexpected"})):
            self.assertFalse(self.valid(extra, self.call, self.end, self.usage, self.terminal))
        self.assertFalse(self.valid(self.call, self.usage, self.end, self.terminal))
        self.assertFalse(self.valid(self.call, self.end, dict(self.usage, model="other"), self.terminal))

    def test_types_and_names(self):
        for arg in ['{"ok":1}', '{"ok":true,"ok":true}', '{"ok":true,"extra":1}', '{']:
            self.call["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = arg
            self.assertFalse(self.valid(self.call, self.end, self.usage, self.terminal))

    def test_error_only(self):
        err = {"error": {"type": "server_error", "message": "Model did not generate a valid tool call for the requested tool_choice"}}
        def rejected(*events):
            return verify(wire(*events), "lab", "read", {}, expect_error=True)
        self.assertTrue(rejected(err, self.terminal))
        self.assertFalse(rejected(self.call, err, self.terminal))
        self.assertFalse(rejected(err))
        self.assertFalse(rejected({"error": {"message": "unrelated"}}, self.terminal))
