"""Loopback regression using two synthetic layers. Tests cache correctness only."""
import argparse
import http.client
import json
from pathlib import Path
import tempfile

from chat_prefix import HOST, MODEL, fixture, render, server, shared_length


def probe(port, _):
    results, hits, previous = {}, {}, []
    for name, length, change, suffix in [
            ("cold", 12310, None, "one"),
            ("follow", 12310, None, "two"),
            ("repeat", 12310, None, "two"),
            ("longer", 12361, None, "second question"),
            ("early", 12310, 100, "two"),
            ("middle", 12310, 6178, "two"),
            ("outside", 12310, 11909, "two"),
            ("small", 4091, None, "one"),
            ("small2", 4091, None, "two")]:
        msgs = [{"role": "system", "content": "tables"},
                {"role": "user", "content": ""}]
        fill = length - len(render(msgs)) - len(suffix)
        txt = ("b" if length < 8192 else "a") * fill + suffix
        if change is not None:
            txt = txt[:change] + "z" + txt[change+1:]
        msgs[-1]["content"] = txt
        prompt = render(msgs)
        data = dict(model=MODEL, max_tokens=4, stream=False, messages=msgs,
                    reasoning_effort="none", temperature=0, chat_template_kwargs={"enable_thinking": False})
        h = http.client.HTTPConnection(HOST, port, timeout=90)
        try:
            h.request("POST", "/v1/chat/completions", json.dumps(data), {"Content-Type": "application/json"})
            r = h.getresponse()
            out = json.loads(r.read())
            assert r.status == 200, (r.status, out)
        finally:
            h.close()
        u, c = out["usage"], out["choices"][0]
        n, hit = u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"]
        cap = max((shared_length(x, prompt) for x in previous), default=0)
        assert n == length == len(prompt) and 0 <= hit <= cap and hit < n, (name, n, hit, cap)
        assert c["message"]["content"] == "AAAA" and u["completion_tokens"] == 4
        if name in ("early", "middle", "outside", "small", "small2"):
            assert not hit, (name, hit, cap)
        previous.append(prompt)
        results[name] = (n, c["message"], c["finish_reason"], u["completion_tokens"])
        hits[name] = hit
    return results, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    exe = parser.parse_args().launcher.resolve(strict=True)
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    with tempfile.TemporaryDirectory(prefix="lmc-tail-") as tmp:
        root = Path(tmp)
        model = root/"model"
        fixture(model)
        cfg = model/"config.json"
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), max_position_embeddings=16384)))
        for enabled in (False, True):
            home = root/str(enabled)
            replies, hits = server(exe, model, home, True, probe=probe, edit_window=True, document_tail=enabled)
            print("enabled", enabled, hits, flush=True)
            assert hits["cold"] == 0 and hits["repeat"] == 12309
            if not enabled:
                assert hits["follow"] == hits["longer"] == 0
                base = replies
            else:
                assert replies == base
                assert 12000 < hits["follow"] == hits["longer"] < 12310, hits
                assert hits["follow"] % 32 == 0
        print("PASS paired one-message document, true prefix bound, edits and replay")


if __name__ == "__main__":
    main()
