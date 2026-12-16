"""Regrade synthetic HT33 holdouts and check the recorded validation arms, offline."""

import hashlib
import json
from pathlib import Path
from statistics import median

from ht33_report import MLFIX, positive, read_summary, require

DATA = Path(__file__).resolve().parents[2] / "docs/research/ht33"
QUESTIONS_SHA256 = "6db62e0b65c0ee5bcbfea0f0f5f8d55f9af4a3ba56364635bf598e6ba65e24b5"
IDS = [f"{group}{i:02d}" for group, count in (("TW", 8), ("PY", 8), ("TK", 4))
       for i in range(1, count + 1)]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def grade(questions, responses):
    return grade_cases(questions, responses, IDS)


def grade_cases(questions, responses, ids):
    """Compare parsed tool arguments including their JSON types. Never execute a tool or code."""
    require([q["id"] for q in questions] == ids and len(set(ids)) == len(ids), "incomplete questions")
    expected = set(ids) | {k + "reply" for k in ids if k.startswith("TK")}
    missing = expected - responses.keys()
    require(all(k.startswith("TK") and k.endswith("reply") for k in missing), "missing primary")
    require(set(responses) == (expected - missing) | {"short817", "short818"}, "missing result")

    def matches(item, value, stream, tool=False):
        status, error, body, finish, done, n, generated, alias_ok, calls = responses[item]
        require(status == 200 and alias_ok is True and error is None, "invalid response")
        require((type(done) is int and done == 1) if stream else done is None, "stream")
        require(type(n) is int and type(generated) is int and n > 0 and generated > 0
                and n + generated <= 196608, "usage")
        if tool:
            return (finish == "tool_calls" and not body.strip()
                    and canonical(calls) == canonical([[value["name"], value["arguments"]]]))
        return finish == "stop" and not calls and body.strip() == value

    for i in (817, 818):
        require(matches(f"short{i}", str(280917 + 19 * i), False), "health probe")
    scores = {}
    for q in questions:
        key = q["id"]
        if key.startswith("TK"):
            scores[key] = matches(key, q["expected"], q["stream"], tool=True)
            if key + "reply" in missing:
                require(not scores[key], "valid call has no return")
                scores[key + "reply"] = False  # unissued check remains in the denominator
            else:
                returned = matches(key + "reply", q["code"], True)
                scores[key + "reply"] = scores[key] and returned
        else:
            scores[key] = matches(key, q["answer"], True)
    return scores


def verify_pair(pair):
    require(pair["inputs_changed"] == [] and pair["changed"] == [], "paired change")
    require(len(pair["results"]) == 2 and pair["results"][0] == pair["results"][1], "digest")
    for arm in ("a", "b"):
        misses = pair["failed_" + arm]
        require(len(set(misses)) == len(misses), "duplicate failure")
        require(pair["score_" + arm] + len(misses) == pair["cases"], "denominator")
    require(pair["failed_a"] == pair["failed_b"], "changed misses")
    require(pair["requests"] >= pair["cases"] > 0, "case count")


def verify(doc, questions, arms, build):
    require((doc["commit"], doc["binary"]) == build, "build")
    require(doc["adapter"] == MLFIX and type(doc["scale"]) is int and doc["scale"] == 1, "adapter")
    require(doc["kv_bits"] == 16 and doc["context"] == 196608, "configuration")
    room = doc["room"]
    require(room["off"] == 200 and room["on"] == room["over_status"] == 400, "context guard")
    require(room["changed"] == ["full"] and room["tool_ok"] is True, "recovery")
    require(all(positive(room[k]) for k in ("on_s", "off_s")), "timing")
    for name in ("mixnew", "langnew", "hold"):
        verify_pair(doc[name])
    verify_pair(doc["cancel"])
    cancelled = doc["cancel"]
    require(cancelled["score_a"] == cancelled["score_b"] == cancelled["cases"] == 8, "cancellation checks")
    for kind in ("base", "fast"):
        probe = cancelled[kind]
        for phase in ("prefill", "decode"):
            require(positive(probe[phase]["close_ms"]) and positive(probe[phase]["next_complete_ms"]),
                    "recovery timer")
        records = probe["prefill"]["evidence"]
        cuts = [json.loads(s.split(" ", 1)[1]) for s in records if s.startswith("[night-yield] ")]
        require(len(cuts) == 1 and cuts[0]["aborted"] == 1 and cuts[0]["saved"] == 1, "saved cancel")
        require(cuts[0]["checkpoint"] == probe["later_hit"]["fresh"] < probe["prefill"]["prompt"],
                "replay after cancellation")
        require(any(" gen=3 " in e for e in probe["decode"]["evidence"]), "stream stopped early")
    mix = doc["mixnew"]
    for waves in (mix["wave_a"], mix["wave_b"]):
        require([w["count"] for w in waves] == [4, 8, 16], "waves")
        for w in waves:
            require(w["succeeded"] == w["count"] + 1 and w["host_cached"] == 0, "wave result")
            require(0 <= w["before"] <= w["count"], "queue count")
            require(positive(w["guest_max"]) and positive(w["host"]), "wall clock")
            timeline = w["timeline"]
            require(len(timeline) == w["count"], "missing request")
            require([t["kind"] for t in timeline] == ["digits", "tool"] * (w["count"] // 2), "kind")
            require(all(positive(t["start_s"]) and positive(t["first_s"]) and t["end_s"] >= t["first_s"]
                        and positive(t["generated"]) and positive(t["prompt"]) for t in timeline), "request time")
            require(max(t["end_s"] for t in timeline) == w["guest_max"], "guest max")
            require(max(t["first_s"] for t in timeline) == w["first_max"], "guest event")
            require(median(t["end_s"] for t in timeline) == w["guest_median"], "guest median")
            require(median(t["first_s"] for t in timeline) == w["first_median"], "guest median first")
            require(sum(t["start_s"] + t["end_s"] < w["host"] for t in timeline) == w["before"], "order")
    hold = doc["hold"]
    missing = hold["unissued"]
    require(len(arms) == 2 and hold["requests"] + len(missing) == 26 and hold["cases"] == 24, "holdout size")
    require(all(len(arm) == hold["requests"] and
                sorted(k + "reply" for k in IDS if k.startswith("TK") and k + "reply" not in arm) == missing
                for arm in arms), "unexpected missing replies")
    require([digest(arm) for arm in arms] == hold["results"], "holdout content")
    scores = [grade(questions, arm) for arm in arms]
    for each, label in zip(scores, ("a", "b")):
        require(sum(each.values()) == hold["score_" + label], "score")
        require(sorted(k for k, v in each.items() if not v) == hold["failed_" + label], "failures")
    for prefix in ("TW", "PY", "TK"):
        items = [k for k in scores[0] if k.startswith(prefix)]
        counts = [sum(each[k] for k in items) for each in scores] + [len(items)]
        require(counts == hold["category"][prefix], "category")
    return hold["category"]


def inputs():
    blob = (DATA / "holdout.json").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == QUESTIONS_SHA256, "question set")
    builds = {(r["commit"], r["binary"]) for r in read_summary("current")["runs"]}
    require(len(builds) == 1, "ambiguous build")
    return (json.loads((DATA / "validation.json").read_text(encoding="utf-8")), json.loads(blob),
            json.loads((DATA / "answers.json").read_text(encoding="utf-8")), builds.pop())


if __name__ == "__main__":
    print(json.dumps(verify(*inputs()), indent=2))
