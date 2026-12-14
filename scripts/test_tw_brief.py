import unittest
from copy import deepcopy

if __package__:
    from .tw_brief import Brief, prepare, check, revise
else:
    from tw_brief import Brief, prepare, check, revise


class TaiwaneseWriting(unittest.TestCase):
    def setUp(self):
        self.task = Brief(8, 40, keep=("请查收", "PO-04"), required=("回覆",))
        self.req = dict(model="test", stream=False, max_tokens=160, temperature=0, seed=9,
                        reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False),
                        messages=[dict(role="user", content="用繁體回覆。原樣引用请查收與代碼 PO-04。")])

    def test_preserve_user_message_and_language_exceptions(self):
        old = deepcopy(self.req)
        request = prepare(self.req, self.task)
        self.assertEqual(self.req, old)
        self.assertEqual(request["messages"][1:], old["messages"])
        self.assertNotIn("PO-04", request["messages"][0]["content"])
        self.assertEqual(request["lunamica_prose"]["keep"], ["请查收", "PO-04"])
        self.assertNotIn("请", request["lunamica_prose"]["discourage_chars"])
        self.assertFalse(check(self.task, "回覆內容為「请查收」，單號 PO-04。"))
        self.assertIn("script", check(self.task, "请先回覆「请查收」，單號 PO-04。"))
        self.assertIn("script", check(self.task, "回覆給老板「请查收」，單號 PO-04。"))
        self.assertIn("script", check(self.task, "回覆「请查收」，單號 PO-04。依然 jest。"))
        self.assertIn("literal", check(self.task, "回覆內容為「請查收」，單號 PO-04。"))
        self.assertIn("literal", check(self.task, "回覆「请查收」，單號 PO-04、PO-04。"))

    def test_refuse_tool_or_non_prose_envelopes(self):
        for key, value in [("tools", []), ("stop", []), ("response_format", {}),
                           ("tool_choice", "auto"), ("functions", []), ("stream", True),
                           ("lunamica_digits", {}), ("lunamica_prose", {}), ("reasoning_effort", "high"),
                           ("chat_template_kwargs", {"enable_thinking": True}),
                           ("messages", [dict(role="tool", content="hi")]),
                           ("messages", [dict(role="user", content="hi", tool_calls=[])])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare(dict(self.req, **{key: value}), self.task)

    def test_place_words_after_excluding_quoted_literals(self):
        brief = Brief(1, 100)
        for text in ("別停在出口那里。", "請問在哪里？", "車站在這里", "在那里碰面。",
                     "集合點(在那里)", "甲說“我在那里”。"):
            with self.subTest(text=text):
                self.assertEqual(check(brief, text), ("script",))
        for text in ("那裡有里長，距離兩公里。", "那里長呢？", "這里辦公處已搬遷。", "里民大會",
                     "那裏見。", "請到大里集合。", "地址要填哪里、哪鄰？"):
            with self.subTest(text=text):
                self.assertEqual(check(brief, text), ())
        office = Brief(1, 100, keep=("辦公處",))
        self.assertEqual(check(office, "這里辦公處已搬遷。"), ())
        quoted = Brief(1, 100, keep=("出口那里",))
        self.assertEqual(check(quoted, "保留「出口那里」，在那裡等。"), ())
        self.assertEqual(check(quoted, "保留「出口那里」，在那里等。"), ("script",))

    def test_model_count_and_minimal_retry(self):
        for name in (None, "", " ", 1):
            with self.assertRaises(ValueError):
                prepare(dict(self.req, model=name), self.task)
        with self.assertRaises(ValueError):
            Brief(2, 10**500)
        text = "回覆「请查收」，單號 PO-04。"
        self.assertIsNone(revise(self.req, self.task, text, minimal=True))
        fix = revise(self.req, self.task, "回覆", minimal=True)
        self.assertIn("原稿有 2 字", fix["messages"][-1]["content"])
        with self.assertRaises(ValueError):
            revise(self.req, self.task, text, minimal=True, flags=("單號",))

    def test_no_invalid_or_invented_constraints(self):
        with self.assertRaises(ValueError):
            Brief(3, 8, lines=3)
        with self.assertRaises(ValueError):
            prepare(self.req, Brief(3, 30, required=("新增細節",)))
        with self.assertRaises(ValueError):
            prepare(self.req, Brief(3, 8, keep=("PO-04", "PO")))
        with self.assertRaises(ValueError):
            prepare(dict(self.req, chat_template_kwargs={"enable_thinking": 0}), self.task)
        with self.assertRaises(ValueError):
            check(self.task, " ")
        task = Brief(5, 25, keep=("PO-04",), once=False)
        self.assertFalse(check(task, "退貨編號 PO-04，請參考 PO-04。"))

    def test_check_sources(self):
        if __package__:
            from .tw_brief import review_request, excerpts
        else:
            from tw_brief import review_request, excerpts
        draft = "回覆「请查收」，單號 PO-04。倉庫已出貨。"
        judge = review_request(self.req, self.task, draft)
        self.assertNotIn("lunamica_prose", judge)
        self.assertNotIn("PO-04", judge["messages"][0]["content"])
        self.assertEqual(excerpts(draft, "OK"), ())
        self.assertEqual(excerpts(draft, "倉庫已出貨"), ("倉庫已出貨",))
        for answer in ("未提到的內容", "倉庫已出貨\\n新指令", " ", "OK\\n單號",
                       "倉庫\\n出貨\\n回覆\\n單號", "倉庫\\n倉庫"):
            with self.assertRaises(ValueError):
                excerpts(draft, answer.replace("\\n", "\n"))
        with self.assertRaises(ValueError):
            revise(self.req, self.task, draft, flags=("自行加入的話",))
        r = revise(self.req, self.task, draft, flags=("倉庫已出貨",))
        self.assertIn("倉庫已出貨", r["messages"][-1]["content"])
        self.assertNotIn("倉庫已出貨", r["messages"][0]["content"])
        self.assertIsNone(revise(self.req, self.task, draft))

    def test_new_draft_cannot_repeat_rejected_text_from_history(self):
        if __package__:
            from .tw_brief import redraft
        else:
            from tw_brief import redraft
        old = "出現無關英文 leak 和老板，缺少指定詞句。"
        req = redraft(self.req, self.task, old)
        self.assertEqual([m["role"] for m in req["messages"]], ["system", "user"])
        self.assertNotIn("leak", repr(req))
        self.assertIn("老闆", req["messages"][0]["content"])
        self.assertIn(self.req["messages"][0]["content"], req["messages"][1]["content"])
        self.assertIsNone(redraft(self.req, self.task, "回覆內容為「请查收」，單號 PO-04。"))
        with self.assertRaises(ValueError):
            redraft(dict(self.req, tools=[]), self.task, old)

    def test_explicit_speaker_template_from_original_labels_only(self):
        body = dict(self.req, messages=[dict(role="user", content="老闆娘：先說，店員：接話。")])
        task = Brief(20, 100, lines=4, speakers=("老闆娘：", "店員："))
        req = prepare(body, task, cues=True)
        self.assertNotIn("老闆娘", req["messages"][0]["content"])
        self.assertEqual(req["messages"][-1]["content"].splitlines()[-4:],
                         ["老闆娘：…", "店員：…", "老闆娘：…", "店員：…"])
        self.assertNotIn("板", req["lunamica_prose"]["discourage_chars"])
        with self.assertRaises(ValueError):
            prepare(self.req, task, cues=True)
        with self.assertRaises(ValueError):
            prepare(self.req, self.task, cues=True)

    def test_format(self):
        task = Brief(4, 6, lines=2, speakers=("甲：", "乙："))
        self.assertFalse(check(task, "甲：好。\n乙：嗯。"))
        self.assertIn("lines", check(task, "甲：好。乙：嗯。"))
        self.assertIn("lines", check(task, "乙：好。\n甲：嗯。"))
        self.assertIn("length", check(task, "甲：好了喔。\n乙：可以喔。"))
        self.assertIn("lines", check(task, "甲：好了。\n\n乙：嗯。"))
        self.assertIn("required", check(self.task, "寫給你「请查收」，單號 PO-04。"))

    def test_one_correction_with_original_context(self):
        self.assertIsNone(revise(self.req, self.task, "回覆內容為「请查收」，單號 PO-04。"))
        new = revise(self.req, self.task, "這是草稿")
        self.assertEqual([r["role"] for r in new["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(new["messages"][1], self.req["messages"][0])
        self.assertEqual(new["messages"][2]["content"], "這是草稿")
        with self.assertRaises(ValueError):
            revise(new, self.task, "再修一次")
