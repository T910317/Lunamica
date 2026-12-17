"""Verify recorded responses and recompute metrics offline. No model, network or raw prompts required."""
import json
import re
from statistics import median

from inputs import HERE, cases, digest


def check_case(row, case):
    name, body, expected = case
    assert name == row["name"] and row["request_sha"] == digest(body), name
    n, hit, gen = (row[x] for x in ("n", "hit", "gen"))
    assert 0 <= hit < n and 0 < gen <= body["max_tokens"]
    assert 0 < row["first_s"] <= row["last_s"] <= row["wall_s"]
    assert re.fullmatch("[0-9a-f]{64}", row["answer_sha"])
    if expected is None:
        # The length-limited sample is a timing probe. No semantic grade.
        assert name == "prose0" and row["end"] == "length" and gen == 192
        return
    if isinstance(expected, dict):
        text, calls, end = "", [expected], "tool_calls"
    else:
        text, calls, end = expected, [], "stop"
    ok = row["end"] == end and row["answer_sha"] == digest([text, calls, end, n, gen])
    assert row["correct"] is ok, name


def check_wave(run, use_documents):
    rows = run["rows"]
    assert len(rows) == 64 and len(run["batches"]) == 16
    assert len({x["request_sha"] for x in rows}) == 64
    assert len({x["answer_sha"] for x in rows}) == 64
    assert all(x["correct"] and x["gen"] == 6 and x["n"] in range(16428, 16461) for x in rows)
    assert all(x["hit"] == 0 for x in rows[:4])
    if use_documents:
        assert all(x["hit"] in (16288, 16320) for x in rows[4:])
    else:
        assert all(x["hit"] == 0 for x in rows)
    assert run["wall_s"] == max(x["elapsed_s"] for x in rows)
    last = 0
    for i, (start, end) in enumerate(run["batches"]):
        assert last <= start < end
        for x in rows[4*i:4*i+4]:
            assert start <= x["start_s"] < x["elapsed_s"] <= end
        last = end


def check(data):
    assert __debug__, "please disable Python optimization"
    runs = data["runs"]
    for pair in data["programs"].values():
        assert len(pair) == 2 and all(re.fullmatch("[0-9a-f]{64}", x) for x in pair)
    assert set(data["programs"]) == {"2", "3"}
    plan = {f"cold{i}": ("cold", 1133 + i) for i in range(1, 6)}
    plan.update(docs=("bursts", 2235), tools=("toolset", 2348), quality=("quality", 1134),
                limit=("cap", 11))
    expected = {f"{key}-{m}" for key in plan for m in ("gpu", "ane")} | {"warm"}
    expected.update(("plain", "quality-baseline", "tools-baseline", "cold1-baseline"))
    assert set(runs) == expected
    for key, run in runs.items():
        if key == "warm":
            kind, seed, mode = "warm", 1134, "ane"
        elif key == "plain":
            kind, seed, mode = "nocache", 2235, "gpu"
        else:
            prefix, mode = key.split("-")
            kind, seed = plan[prefix]
        assert (run["kind"], run["seed"], run["mode"]) == (kind, seed, mode)
        generated = list(cases(kind, seed))
        assert len(run["rows"]) == len(generated)
        for row, case in zip(run["rows"], generated):
            check_case(row, case)
        misses = [r["name"] for r in run["rows"] if not r["correct"]]
        assert misses == {"quality": ["code0"], "toolset": ["tw0"]}.get(kind, []), key
        if kind in ("nocache", "bursts"):
            check_wave(run, kind == "bursts")
        if kind == "cap":
            assert [x["hit"] for x in run["rows"]] == [0, 190464]
            assert all(x["n"] == 196544 for x in run["rows"])
        if kind == "cold":
            assert run["rows"][0]["hit"] == 0
            if mode == "ane":
                assert run["ane_events"] > 0

    def signature(key):
        return [(x["request_sha"], x["answer_sha"]) for x in runs[key]["rows"]]

    for name in plan:
        assert signature(name + "-gpu") == signature(name + "-ane")
    assert signature("warm")[0] == signature("cold1-ane")[0]
    assert [x["hit"] for x in runs["warm"]["rows"]] == [0, 37792]
    for mode in ("gpu", "ane"):
        cold = [runs[f"cold{i}-{mode}"]["rows"][0] for i in range(1, 6)]
        times = [r["first_s"] for r in cold]
        speed = sum(r["n"] for r in cold) / sum(times)
        long = runs["limit-" + mode]["rows"]
        wave = runs["docs-" + mode]
        assert signature("tools-" + mode)[:4] == signature("quality-" + mode)[:4]
        sample = runs["quality-" + mode]["rows"][-1]
        dc = (sample["gen"] - 1) / (sample["last_s"] - sample["first_s"])
        print(f"{mode} 38k median {median(times):.3f}s, effective {speed:.1f} tok/s")
        print(f"  192K first, edit {long[0]['first_s']:.3f}s, {long[1]['first_s']:.3f}s")
        print(f"  64 requests {wave['wall_s']:.3f}s, one 192-token decode {dc:.2f} tok/s")
    for prefix in ("quality", "tools", "cold1"):
        left = runs[prefix + "-baseline"]["rows"]
        right = runs[prefix + "-gpu"]["rows"]
        for a, b in zip(left, right):
            assert a["request_sha"] == b["request_sha"]
            assert a["correct"] == b["correct"]
            different = a["name"] in ("code0", "tw0", "prose0")
            assert (a["answer_sha"] != b["answer_sha"]) == different
    assert signature("plain") == signature("docs-gpu")
    t = runs["plain"]["wall_s"]
    print(f"GPU without document option {t:.3f}s, ratio vs combined {t / runs['docs-ane']['wall_s']:.2f}x")
    print("PASS prompt and response checks, including the two recorded failures per mode")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check(json.loads((HERE / "trace.json").read_text(encoding="utf-8")))
