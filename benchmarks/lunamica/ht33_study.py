"""Rebuild the synthetic low-effort and tool-schema follow-ups. All checks are offline."""

import copy
import hashlib
import json
from statistics import median

from ht33_replay import body, short
from ht33_report import MLFIX, positive, require, read_summary
from ht33_validation import DATA, QUESTIONS_SHA256, digest, grade_cases

FILES = {"holdout": QUESTIONS_SHA256,
         "freshrc": "840a3f4d65ea73d68122357673c0e944c52c448e351abfab6d4f15458cf70b18",
         "sites": "7c03985296e8b9f713f5c382ba942ba4a03c08e35fb8544228340c30270b88a4"}
PROFILES = ("none", "low", "plain", "clear")
DIRECT = [f"{group}{i:02d}" for group in "RC" for i in range(1, 9)]
NOTE = "只填地名，原字照抄，不含尾端的「分館」兩字。"
ASK_CODE = "請只回覆前一筆座位查詢結果的 code 值，六位數字原樣照抄。不要再查，也不要解釋。"


def load(name):
    blob = (DATA / (name + ".json")).read_bytes()
    if name in FILES:
        require(hashlib.sha256(blob).hexdigest() == FILES[name], "changed " + name)
    return json.loads(blob)


def questions(profile):
    require(profile in PROFILES, "profile")
    fresh = load("freshrc")
    tools = [q for q in load("holdout") if q["id"].startswith("TK")]
    if profile in ("plain", "clear"):
        more = []
        for original, extra in zip(tools, load("sites")):
            case = copy.deepcopy(original)
            for field in ("id", "prompt", "code"):
                case[field] = extra.pop(field)
            case["expected"]["arguments"] = extra
            more.append(case)
        tools.extend(more)
    if profile == "clear":
        for question in tools:
            for spec in question["tools"]:
                field = spec["function"]["parameters"]["properties"]["site"]
                require(field == {"type": "string", "description": "分館地名，保留原字"}, "unexpected schema")
                field["description"] = NOTE
    return fresh + tools


def request(question, profile, *, reply=False):
    """A replayed return is synthetic. The live run used the actual preceding call ID."""
    require(profile in PROFILES, "profile")
    tool = "tools" in question
    low = profile == "low" or (profile in ("plain", "clear") and not tool)
    mode = dict(reasoning_effort="low" if low else "none", chat_template_kwargs={"enable_thinking": low})
    if not tool:
        require(not reply, "unexpected tool result")
        return body(question["prompt"], 512, **mode)

    choice = question["choice"]
    expected = question["expected"]
    if choice == "named":
        choice = {"type": "function", "function": {"name": expected["name"]}}
    x = body(question["prompt"], 512, stream=reply or question["stream"], tools=question["tools"],
             tool_choice="none" if reply else choice, **mode)
    if reply:
        # The returned arguments were serialized in tool property order.
        prop = next(t["function"]["parameters"]["properties"] for t in question["tools"]
                    if t["function"]["name"] == expected["name"])
        fields = {key: expected["arguments"][key] for key in prop}
        args = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        func = dict(name=expected["name"], arguments=args)
        result = json.dumps(dict(code=question["code"], available=True))
        # The experiment client retained only the function and ID when
        # reassembling a streamed call. Non-streamed calls kept their type.
        call = dict(id="call", function=func)
        if not question["stream"]:
            call["type"] = "function"
        x["messages"].extend([
            dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id="call", name=func["name"], content=result),
            dict(role="user", content=ASK_CODE)])
    return x


def rebuild(profile, responses):
    inputs = {"short817": short(817)}
    for q in questions(profile):
        name = q["id"]
        inputs[name] = request(q, profile)
        if name + "reply" in responses:
            inputs[name + "reply"] = request(q, profile, reply=True)
    inputs["short818"] = short(818)
    return inputs


def summarize(profile, sample):
    rows = questions(profile)
    n = 4 if profile in ("none", "low") else 8
    expected = DIRECT + [f"TK{i:02d}" for i in range(1, n + 1)]
    answers = sample["outputs"]
    scores = grade_cases(rows, answers, expected)
    bodies = rebuild(profile, answers)
    require(digest(bodies) == sample["input_sha256"], "replayed request")
    require(sample["output_sha256"] == [digest(answers)] * 2, "output change")
    failed = sorted(k for k, ok in scores.items() if not ok)
    require(failed == sample["failed"], "failure list")
    require(len(sample["arms"]) == 2, "missing arm")
    for arm in sample["arms"]:
        require(arm.keys() == answers.keys() and all(map(positive, arm.values())), "latency")
    times = [dict(total_s=round(sum(arm[k] for k in DIRECT), 4),
                  median_s=round(median(arm[k] for k in DIRECT), 6)) for arm in sample["arms"]]
    return dict(reasoning=sum(scores[k] for k in DIRECT[:8]), coding=sum(scores[k] for k in DIRECT[8:]),
                calls=sum(scores[k] for k in expected[16:]), echoes=sum(scores[k+"reply"] for k in expected[16:]),
                tools=n, passed=sum(scores.values()), cases=len(scores), text=times)


def check_build(doc):
    current = {(r["commit"], r["binary"]) for r in read_summary("current")["runs"]}
    require(current == {(doc["commit"], doc["binary"])}, "build")
    require(doc["adapter"] == MLFIX and doc["kv_bits"] == 16, "adapter or KV")


def verify(doc):
    check_build(doc)
    cases = doc["cases"]
    require(set(cases) == set(PROFILES), "conditions")
    result = {p: summarize(p, cases[p]) for p in PROFILES}
    for name in ("plain", "clear"):
        for key in DIRECT:
            require(cases[name]["outputs"][key] == cases["low"]["outputs"][key], "short task changed")
    return result

def verify_diagnostics(doc):
    """Check the timing and consistency of the original short-answer ablations."""
    check_build(doc)
    plan = [(128, "none", False), (512, "none", False), (128, "none", True), (512, "low", False)]
    require(len(doc["cases"]) == len(plan) and bool(doc["system"]), "diagnostic coverage")
    prompts = {q["id"]: q["prompt"] for q in load("holdout") if not q["id"].startswith("TK")}
    for row, spec in zip(doc["cases"], plan):
        require((row["cap"], row["reasoning_effort"], row["system"]) == spec, "diagnostic controls")
        limit, mode, use_system = spec
        built = {k: body(p, limit, system=doc["system"] if use_system else None, reasoning_effort=mode,
                         chat_template_kwargs={"enable_thinking": mode == "low"}) for k, p in prompts.items()}
        require(row["input_sha256"] == digest(built), "short prompt")
        require(len(row["arms"]) == 2 and row["differences"] == [], "comparison")
        fixed = []
        for arm in row["arms"]:
            records = arm["records"]
            require([t["id"] for t in records] == list(prompts), "question order")
            require(all(positive(t["wall_s"]) and 0 < t["generated"] <= limit and
                        t["end"] in ("length", "stop") and type(t["ok"]) is bool and
                        t["saw_reasoning"] is (mode == "low") for t in records), "record")
            require(sum(t["generated"] for t in records) == arm["tokens"], "token count")
            require(sum(t["saw_reasoning"] for t in records) == arm["reasoning"], "effort")
            require(sum(t["end"] == "length" for t in records) == arm["cut"], "truncated")
            require(median(t["wall_s"] for t in records) == arm["wall_s"] and
                    round(sum(t["wall_s"] for t in records), 4) == arm["total_s"], "diagnostic time")
            for kind in ("tw", "py"):
                require(sum(t["ok"] for t in records if t["id"].startswith(kind.upper())) == arm[kind], kind)
            fixed.append([{k: v for k, v in t.items() if k not in ("wall_s", "first_s")} for t in records])
        require(fixed[0] == fixed[1], "diagnostic outputs")


if __name__ == "__main__":
    verify_diagnostics(load("diagnostics"))
    print(json.dumps(verify(load("study")), indent=2, ensure_ascii=False))
