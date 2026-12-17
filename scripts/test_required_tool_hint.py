import unittest
from copy import deepcopy

if __package__:
    from .required_tool_hint import with_xml_hint
else:
    from required_tool_hint import with_xml_hint


class RequiredToolHints(unittest.TestCase):
    def setUp(self):
        self.body = dict(
            model="lab", messages=[dict(role="system", content="Use the library tool."),
                                  dict(role="user", content="請查天文書。")],
            stream=True, reasoning_effort="none", tool_choice="required",
            tools=[dict(type="function", function=dict(name="books", parameters=dict(
                type="object", properties=dict(available=dict(type="boolean")))))])

    def test_keep_text_parameters_and_original(self):
        for choice in ("required", dict(type="function", function=dict(name="books"))):
            req = dict(self.body, tool_choice=choice)
            original = deepcopy(req)
            for stream in (True, False):
                v = with_xml_hint(dict(req, stream=stream))
                self.assertIn("</parameter>", v["messages"][0]["content"])
                self.assertTrue(v["messages"][0]["content"].startswith(req["messages"][0]["content"]))
                self.assertEqual(v["messages"][1], req["messages"][1])
                self.assertEqual(v["tools"], req["tools"])
                self.assertEqual(v["stream"], stream)
                self.assertEqual(with_xml_hint(v), v)
                v["tools"].clear()
                self.assertEqual(req, original)

    def test_reject_unsupported_and_keep_errors_visible(self):
        for choice in ("auto", "none", None, dict(type="function", function=dict(name="other"))):
            with self.assertRaises(ValueError):
                with_xml_hint(dict(self.body, tool_choice=choice))
        for k, v in [("response_format", {}), ("tools", []), ("tools", self.body["tools"] * 2),
                     ("reasoning_effort", "medium"), ("chat_template_kwargs", {"enable_thinking": True}),
                     ("messages", self.body["messages"][1:]), ("messages", self.body["messages"] * 2),
                     ("messages", [dict(role="system", content=[]), self.body["messages"][1]])]:
            with self.assertRaises(ValueError):
                with_xml_hint(dict(self.body, **{k: v}))
        self.body["tools"][0]["function"]["parameters"]["properties"]["available"]["type"] = "string"
        with self.assertRaises(ValueError):
            with_xml_hint(self.body)
