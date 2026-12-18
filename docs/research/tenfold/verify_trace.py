"""Offline verification of the 16-question HT33 document experiment. No model or network."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOC = "dac777ceb93e57a124145d19940594fdbf1d367e4109b7e23204a8de6168dc63"
PEFT = "44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7"
REVISIONS = {
    "1c575656fe2dab26d59e79f5bcc2e043a4933984": "16110a76685c42e4b65e92b8ff6f781e863fd61e50dbc47a3a159527049d4b63",
    "7da8b635f8d49cf44afc256b00e0c7b6dfdfdba3": "84dec7323c50764e492e8d2424b3e144d124ad63503597956366990cd7b3826a",
}


def request(text):
    body = dict(model="max/qwen4-lab", messages=[dict(role="user", content=text)],
                temperature=0, seed=62, max_tokens=24, stream=True, stream_options={"include_usage": True},
                reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def verify(t, doc):
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    assert t["schema"] == 1 and t["head"] == PEFT
    assert hashlib.sha256(doc).hexdigest() == DOC
    assert t["config"] == "70182ac9da41758b6c5f9bddbc75b56cc93c143e5b3ec808d83bbd09a21c7408"
    for key, expected in (
        ("base", "9375cbe3bc8af73eea29456de576784454a7b98941680ce26a4985b3ebbcd498"),
        ("cases", "44c9ce5b72f69d877dd715b16df1fae4d6f640f4ce79aebb2a04dad92c73413b"),
    ):
        raw = json.dumps(t[key], ensure_ascii=False, separators=(",", ":")).encode()
        assert hashlib.sha256(raw).hexdigest() == expected
    cases, batches = t["cases"], t["batches"]
    assert len(cases) == len({x[3] for x in cases}) == 16
    assert sum(x[4] for x in cases) == 186692
    bodies = []
    for j, (name, suffix, _, digest, n, out) in enumerate(cases):
        assert name == f"R{j+1:02d}" and 11664 <= n <= 11674 and 1 <= out <= 24
        b = request(doc.decode() + suffix)
        assert hashlib.sha256(b).hexdigest() == digest
        bodies.append(b)
    assert [b["variant"] for b in batches] == ["gpu", "bulk", "doc", "ndoc", "shdoc", "gpu", "sh", "doc", "shdoc"]
    assert len({b["id"] for b in batches}) == len(batches)
    for index, arm in enumerate(batches):
        assert arm["revision"] == list(REVISIONS)[int(index >= 5)]
        assert arm["binary"] == REVISIONS[arm["revision"]]
        mode = arm["variant"]
        reuse = mode.endswith("doc")
        hybrid = mode not in ("gpu", "doc")
        shared = mode.startswith("sh")
        flags = ["LUNAMICA_DOCUMENT_TAIL"] if reuse else []
        if hybrid:
            flags.extend(["LUNAMICA_MIXED_ANE", "LUNAMICA_MIXED_ANE_LONG"])
        if shared:
            flags.append("LUNAMICA_MIXED_ANE_SHARED")
        assert sorted(flags) == arm["flags"]
        assert arm["loaded"] == ([[120 if shared else 80, 256]] if hybrid else [])
        # A 256-row execution makes two or three projections per sub-block
        # for each of 40 layers. Restore the cached tail with no new calls.
        calls = (5400 if shared else 3600) if reuse else (88320 if shared else 58880)
        assert arm["completed"] == (calls if hybrid else 0)
        if hybrid:
            assert arm["cores"] > 0
        assert arm["checkpoint"] == ([[11520, 11671, 1]] if reuse else [])
        assert len(arm["samples"]) == len(cases)
        s = 0
        for i, (first, wall, elapsed, hit, text, end, tools) in enumerate(arm["samples"]):
            assert 0 < first <= wall and s + wall <= elapsed + .00001
            assert hit == (11520 if reuse and i else 0)
            assert text == cases[i][2] and end == "stop" and not tools
            s = elapsed
        assert arm["init"] > 0
    return bodies


def print_summary(batches):
    for group in (batches[:5], batches[5:]):
        for arm in group:
            elapsed = arm["samples"][-1][2]
            latency = statistics.median(x[0] for x in arm["samples"][1:])
            print(f"{arm['id']:12} {elapsed:7.3f} s  {group[0]['samples'][-1][2]/elapsed:6.3f}x  later TTFT {latency:6.3f} s  16/16")
    for load in (False, True):
        def mean(i, j):
            return statistics.mean(group[i]["samples"][j][2] + (group[i]["init"] if load else 0)
                                   for group in (batches[:5], batches[5:]))
        ratios = [mean(0, j)/mean(-1, j) for j in range(16)]
        cross = next((j+1 for j, v in enumerate(ratios) if v >= 10), None)
        print(f"startup={load}   {mean(0, 15):.3f} -> {mean(-1, 15):.3f} s   {ratios[-1]:.3f}x   first >=10x: {cross}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit", type=Path, help="write identical request bodies into a NEW directory only")
    args = ap.parse_args()
    trace = json.loads((ROOT/"trace.json").read_text(encoding="utf-8"))
    bodies = verify(trace, (ROOT.parent/"ht33"/"README.md").read_bytes())
    print_summary(trace["batches"])
    if args.emit:
        args.emit.mkdir(mode=0o700, exist_ok=False)
        for j, body in enumerate(bodies):
            with (args.emit/f"R{j+1:02d}.json").open("xb") as out:
                out.write(body)


if __name__ == "__main__":
    main()
