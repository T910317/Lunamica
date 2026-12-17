"""Exercise the shipped Rust entry point against a synthetic two-layer MLX folder.

No download, external port or user model. The output marker tests adapter
selection and serving. It says nothing about language quality.
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import tempfile
import time

from chat_prefix import HOST, fixture, mm

MODEL = "lunamica-qwen4"


def synthetic(root):
    model, adapter = root / "測試 model", root / "輸出 PEFT"
    mm.PATCH_TOKEN = 65
    fixture(model, base_token=66)
    cfg = model / "config.json"
    data = dict(json.loads(cfg.read_text()), max_position_embeddings=196608,
                hidden_size=mm.HIDDEN, shared_expert_intermediate_size=512)
    cfg.write_text(json.dumps(data))
    mm.create_adapter(adapter)
    return model, adapter


def fetch(port, body=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=100)
    try:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json", "Connection": "close"})
        r = conn.getresponse()
        value = r.read()
        assert r.status == 200, (r.status, value[:300])
        return json.loads(value)
    finally:
        conn.close()


def run(exe, home, model, mode, patch=None, build=False):
    env = dict(HOME=str(home), PATH=os.defpath, LUNAMICA_OUTPUT_PEFT="ignored",
               LUNAMICA_MIXED_ANE="1", LUNAMICA_DOCUMENT_TAIL="1")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        args = [exe, "local", "--model", model, "--mode", mode, "--port", str(port)]
        if patch:
            args += ["--adapter", patch]
        sock.listen()
        r = sp.run(args, cwd=home, env=env, timeout=15, capture_output=True)
        assert r.returncode and "連接埠" in r.stderr.decode(errors="replace"), r.stderr[:300]
    log = home / "server.log"
    with log.open("wb") as output:
        p = sp.Popen(args, env=env, cwd=home, stdin=sp.DEVNULL, stdout=output, stderr=sp.STDOUT)
        try:
            until = time.monotonic() + 180
            while time.monotonic() < until:
                assert p.poll() is None, p.returncode
                owned = sp.run(["/usr/sbin/lsof", "-wnP", "-a", "-p", str(p.pid),
                                f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpn"],
                               capture_output=True, text=True, timeout=8)
                lines = [s for s in owned.stdout.splitlines() if s.startswith(("p", "n"))]
                if owned.returncode == 0 and lines == [f"p{p.pid}", f"n{HOST}:{port}"]:
                    break
                time.sleep(.2)
            else:
                raise TimeoutError("child did not bind a private listener")
            meta, = fetch(port)["data"]
            assert meta["id"] == MODEL and meta["context_length"] == meta["max_model_len"] == 32768
            expected = "AAAA" if patch else "BBBB"
            for n in [5, 8500]:
                body = dict(model=MODEL, max_tokens=4, temperature=0, stream=False,
                            reasoning_effort="none", chat_template_kwargs={"enable_thinking": False},
                            messages=[dict(role="user", content="x" * n)])
                reply = fetch(port, body)
                assert reply["choices"][0]["message"]["content"] == expected, reply
                assert reply["usage"]["completion_tokens"] == 4
            trace = log.read_text(errors="replace")
            assert ("native lm_head PEFT enabled" in trace) == bool(patch)
            assert ("正在本機建立 Core ML" in trace) == build
            assert ("ANE prefill: 6 packs (f16, 256 rows, sh, out)" in trace) == (mode == "ane")
            assert "f16 KV" in trace
            print("PASS", mode, expected, "prepared" if build else "no build", flush=True)
        except Exception:
            print(log.read_text(errors="replace")[-1800:], flush=True)
            raise
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=10)


def main(exe):
    assert __debug__
    with tempfile.TemporaryDirectory(prefix="luna-launch-") as path:
        home = Path(path)
        model, patch = synthetic(home)
        before = {p: p.stat().st_mtime_ns for d in (model, patch) for p in d.iterdir()}
        for opts in (["--model", home], ["--model", model, "--adapter", home],
                     ["--model", model, "--mode", "ane"]):
            r = sp.run([exe, "local", *opts], cwd=home, env=dict(HOME=path, PATH=os.defpath),
                       capture_output=True, timeout=10)
            assert r.returncode and r.stderr
        run(exe, home, model, "gpu")
        run(exe, home, model, "gpu", patch)
        run(exe, home, model, "ane", patch, True)
        cache = home / "Library/Caches/Lunamica"
        checksums = sorted(cache.glob("*/*.mlmodelc/mometal.sum"))
        assert len(checksums) == 6
        stamps = [p.stat().st_mtime_ns for p in checksums]
        run(exe, home, model, "ane", patch)
        assert stamps == [p.stat().st_mtime_ns for p in checksums]
        checksums[0].write_text("broken\n")
        run(exe, home, model, "ane", patch, True)
        assert checksums[0].read_text().startswith("v2 ")
        run(exe, home, model, "baseline", patch)
        assert before == {p: p.stat().st_mtime_ns for d in (model, patch) for p in d.iterdir()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    main(parser.parse_args().exe.resolve(strict=True))
