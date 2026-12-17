from copy import deepcopy
import json
import unittest

from handoff_trial import catalog, decode, fixture, lookup, trial
from lookup_gate import restrict_lookup
from lookup_variants import prepare_stage


def text(value):
    return dict(role="assistant", content=value)


def call(c, **patch):
    args = dict(code=c["current"], limit=c["limit"], pending_only=c["pending"])
    args.update(patch)
    fn = dict(name=c["name"], arguments=json.dumps(args))
    return dict(role="assistant", content=None,
                tool_calls=[dict(id="call-5", type="function", function=fn)])


def wire(c):
    fn, = call(c)["tool_calls"]
    events = [
        {"choices": [{"index": 0, "finish_reason": None, "delta": dict(role="assistant")}]},
        {"choices": [{"index": 0, "finish_reason": None, "delta": dict(tool_calls=[dict(fn, index=0)])}]},
        {"choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {}}]},
        {"choices": [], "usage": dict(prompt_tokens=19, completion_tokens=6)}]
    frames = [b"data: " + json.dumps(dict(x, model="test", id="same",
                                         object="chat.completion.chunk")).encode() for x in events]
    return b"\n\n".join([b": keep-alive"] + frames + [b"data: [DONE]", b""])


class TestHandoff(unittest.TestCase):
    def test_wire_must_be_complete(self):
        raw = wire(fixture(0))
        msg, usage = decode(200, raw, "test", True)
        self.assertEqual(usage["prompt_tokens"], 19)
        self.assertEqual(msg["tool_calls"], call(fixture(0))["tool_calls"])
        for broken in (raw[:-1], raw.split(b"data: [DONE]")[0], raw + b"data: [DONE]\n\n",
                       raw.replace(b'"same"', b'"other"', 1), raw.replace(b'"test"', b'"wrong"'),
                       raw.replace(b'"index": 0', b'"index": false'),
                       raw.replace(b'"index": 0', b'"index": 0, "index": 0'),
                       raw.replace(b'data: [DONE]', b'data: {"error":{}}\n\ndata: [DONE]'),
                       raw.replace(b'"prompt_tokens": 19', b'"prompt_tokens": true')):
            with self.assertRaises(ValueError):
                decode(200, broken, "test", True)
        with self.assertRaises(ValueError):
            decode(502, raw, "test", True)

    def test_non_streaming(self):
        obj = dict(model="test", id="id", object="chat.completion",
                   choices=[dict(index=0, message=text("好"), finish_reason="stop")],
                   usage=dict(prompt_tokens=100, completion_tokens=3))
        self.assertEqual(decode(200, json.dumps(obj).encode(), "test", False)[0], text("好"))
        obj["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            decode(200, json.dumps(obj).encode(), "test", False)

    def test_refuse_malformed_or_stale_lookup(self):
        c = fixture(0)
        for patch in (dict(code=c["old"]), dict(code=int(c["current"])), dict(limit=float(c["limit"])),
                      dict(pending_only=int(c["pending"])), dict(extra=True)):
            self.assertIsNone(lookup(c, call(c, **patch)))
        self.assertIsNone(lookup(fixture(3), call(fixture(3), code=fixture(3)["old"])))
        wrong_name = call(c)
        wrong_name["tool_calls"][0]["function"]["name"] = "other"
        self.assertIsNone(lookup(c, wrong_name))
        for patch in (dict(id=""), dict(type="invalid")):
            m = call(c)
            m["tool_calls"][0].update(patch)
            with self.assertRaises(ValueError):
                lookup(c, m)
        m = call(c)
        m["tool_calls"][0]["function"]["arguments"] = '{"code":123,"code":456}'
        with self.assertRaises(ValueError):
            lookup(c, m)
        with self.assertRaises(ValueError):
            trial(0, lambda name, body: dict(role="user", content=c["current"]))

    def test_stop_at_first_failure_and_no_invented_answer(self):
        c = fixture(0)
        failed = trial(0, lambda name, body: text(c["old"]))
        self.assertEqual(failed["checked"], ["update"])
        self.assertFalse(failed["lookup"])
        result = trial(3, lambda name, body: text("未提供") if name == "update" else call(c))
        self.assertEqual(result["failed"], "clarify")
        self.assertFalse(result["lookup"])

    def test_changed_lookup_with_identical_history(self):
        c = fixture(0)
        first = {}
        locations = []
        for altered in (False, True):
            def send(stage, body):
                history = body["messages"]
                if stage in ("update", "choose"):
                    self.assertEqual(first.setdefault(stage, body), body)
                if stage == "update":
                    return text(c["current"])
                if stage == "choose":
                    self.assertEqual(history[-2], text(c["current"]))
                    return call(c)
                if stage == "place":
                    self.assertEqual(history[-2], call(c))
                    self.assertEqual(history[-1]["tool_call_id"], "call-5")
                    locations.append(json.loads(history[-1]["content"])["地點"])
                    return text(locations[-1])
                self.assertEqual(history[-2], text(locations[-1]))
                return text("，".join((c["person"], c["current"], locations[-1])))
            self.assertIsNone(trial(0, send, alternate=altered)["failed"])
        self.assertNotEqual(*locations)

    def test_quota_for_exact_text_never_reduces_tool_generation(self):
        body = dict(max_tokens=192, messages=[text("合成資料")])
        for k in ("update", "recall"):
            self.assertEqual(prepare_stage(k, body, "023456", "bounded")["max_tokens"], 32)
        for k in ("choose", "place"):
            req = dict(body, tool_choice="auto", tools=catalog())
            out = prepare_stage(k, req, "023456", "bounded")
            self.assertEqual(out["max_tokens"], 192 if k == "choose" else 32)
            self.assertEqual(out["tool_choice"], "auto" if k == "choose" else "none")
        self.assertEqual(body["max_tokens"], 192)

    def test_only_apply_to_explicit_catalog_and_state(self):
        body = dict(tool_choice="auto", tools=catalog(), messages=[text("保留此欄")])
        before = deepcopy(body)
        for invalid in ("", "０００００１", True, "123", 123456):
            with self.assertRaises(ValueError):
                restrict_lookup(body, active_code=invalid)
        for patch in (dict(tools=[]), dict(tool_choice="required")):
            with self.assertRaises(ValueError):
                restrict_lookup(dict(body, **patch), active_code=None)
        self.assertEqual(restrict_lookup(body, active_code=None)["tool_choice"], "none")
        self.assertEqual(restrict_lookup(body, active_code="000001"), before)
        for mode in ("compact", "known"):
            for payload in (body, json.loads(json.dumps(body))):
                active = prepare_stage("choose", payload, "000001", mode)
                self.assertEqual(active["tool_choice"], "required" if mode == "known" else "auto")
                self.assertEqual(active["messages"], before["messages"])
                self.assertEqual(len(active["tools"]), 3)
                for new, old in zip(active["tools"], before["tools"]):
                    self.assertEqual(new["function"]["name"], old["function"]["name"])
                    for field, prop in new["function"]["parameters"]["properties"].items():
                        self.assertEqual(prop, {"type": old["function"]["parameters"]["properties"][field]["type"]})
                self.assertEqual(prepare_stage("choose", payload, None, mode)["tool_choice"], "none")
                self.assertEqual(prepare_stage("place", payload, "000001", mode)["tool_choice"], "none")
                self.assertEqual(payload, before)
