"""Input contracts for the offline writing trial."""
from copy import deepcopy
import unittest

if __package__:
    from .message_trial import draft, review
else:
    from message_trial import draft, review


def sample():
    return dict(model="demo", stream=False, reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False},
                temperature=0, seed=62, max_tokens=400,
                messages=[dict(role="user", content="週五取件。"),
                          dict(role="assistant", content="好。"),
                          dict(role="user", content="改週六，幫我寫給同事。")])


class MessageTrial(unittest.TestCase):
    def test_keeps_the_full_correction_without_altering_the_source(self):
        source = sample()
        first = draft(source)
        self.assertEqual(first["messages"][0]["role"], "system")
        self.assertEqual(first["messages"][1:], sample()["messages"])
        first["messages"][1]["content"] = "modified"
        self.assertEqual(source, sample())

    def test_declines_non_trial_requests(self):
        for changed in (dict(tools=[]), dict(stream=True), dict(reasoning_effort="high"),
                        dict(messages=[dict(role="system", content="override")]),
                        dict(messages=[dict(role="user", content=" ")]),
                        dict(messages=[dict(role="user", content="文", name="x")]),
                        dict(messages=sample()["messages"][:-1]),
                        dict(chat_template_kwargs={"enable_thinking": 0})):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                draft(dict(sample(), **changed))

    def test_review_preserves_the_real_draft_only_as_assistant_text(self):
        for size in (1, 3):
            source = sample()
            source["messages"] = source["messages"][-size:]
            body = review(source, "週六。")
            self.assertEqual(body["messages"][1:-2], source["messages"])
            self.assertEqual(body["messages"][-2], dict(role="assistant", content="週六。"))
            self.assertEqual(body["messages"][-1]["role"], "user")
            with self.assertRaises(ValueError):
                review(source, " ")
            with self.assertRaises(ValueError):
                review(body, "重試")
