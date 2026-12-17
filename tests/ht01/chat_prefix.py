"""Metal HTTP regression: python3 -B tests/ht01/chat_prefix.py build/lunamica

Uses the two-layer sparse checkpoint and byte BPE. Needs RAM snapshots.
The fixed AAA output checks transport parity, not semantic model accuracy.
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import tempfile
import time

import mini_model as mm

HOST, MODEL = "127.0.0.1", "lab/chat-prefix"


def fixture(path, *, base_token=65):
    mm.BASE_TOKEN = base_token
    mm.DECODE_INPUTS = (10, 262, 256, 13, 32)
    mm.create_model(path)
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    other = iter(range(256, 512))
    vocab = {chr(i if i in direct else next(other)): i for i in range(256)}
    tags = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>"]
    regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok = dict(normalizer={"type":"NFC"},
               pre_tokenizer=dict(type="Split", pattern={"Regex":regex}, behavior="Isolated", invert=False),
               added_tokens=[dict(id=i+256, content=t, special=True) for i,t in enumerate(tags)],
               model=dict(type="BPE", vocab=vocab, merges=[]))
    (path/"tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")


def cases():
    # Five unrelated pinned systems compete for the six snapshot slots.
    for i in range(5):
        yield f"noise-{i}", f"other{i}"+"p"*95, [], "ok", False
    chat, suggest = ("role "*28 + mode for mode in ("story","ideas"))
    hist = ["start:"+"x"*750, "reply:"+"y"*520]
    yield "chat", chat, hist, "write", False
    yield "suggest", suggest, hist, "ideas", False
    yield "chat-tail", chat, hist, "continue", True
    yield "suggest-tail", suggest, hist, "options", True
    more = hist + ["next", "new answer"]
    yield "chat-grow", chat, more, "tell", True
    yield "suggest-grow", suggest, more, "pick", True
    yield "chat-new-tail", chat, more, "again", True
    yield "suggest-new-tail", suggest, more, "choose", True
    yield "early-edit", chat, ["Start:"+hist[0][6:], *more[1:]], "again", False
    yield "no-history-match", chat, ["a"*760, "b"*540], "again", False
    # Both assistant ends qualify here. Only the last should have been saved.
    fresh = "separate "+"s"*130
    yield "two-assistants", fresh, more, "write", False
    yield "middle-edit", fresh, hist+["Next","new answer"], "write", False
    # Byte-level Qwen4 overhead for one user/assistant pair is 8+15.
    for length in (1023, 1024, 1025):
        system = f"limit-{length} "+"b"*130
        short = ["u"*(length-23-50), "v"*50]
        yield f"seed-{length}", system, short, "one", False
        yield f"reuse-{length}", system, short, "two", length >= 1024


def render(messages):
    # For these ASCII inputs with zero BPE merges each character is one
    # token. Use four distinct single-character placeholders for specials.
    def block(role, text):
        return "\x01"+role+"\n"+("\x03\x04" if role=="assistant" else "")+text+"\x02\n"
    prompt = block("system","Reasoning effort is set to off.")
    for m in messages:
        prompt += block(m["role"], m["content"])
    return prompt + "\x01assistant\n\x03\x04"


def shared_length(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def exercise(port, enabled):
    previous, rows = [], {}
    for tag, system, history, last, reuse in cases():
        messages = [dict(role="system", content=system)]
        messages.extend(dict(role="assistant" if i % 2 else "user", content=t)
                        for i,t in enumerate(history + [last]))
        request = dict(model=MODEL, messages=messages, temperature=0, max_tokens=3, stream=False,
                       reasoning_effort="none", chat_template_kwargs={"enable_thinking":False})
        conn = http.client.HTTPConnection(HOST, port, timeout=45)
        try:
            conn.request("POST","/v1/chat/completions",json.dumps(request).encode(),
                         {"Content-Type":"application/json","Connection":"close"})
            response = conn.getresponse()
            data = json.loads(response.read())
            assert response.status == 200 and data["model"] == MODEL, (tag, response.status)
        finally:
            conn.close()
        out, usage = data["choices"][0], data["usage"]
        n, hit = usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]
        tokens = render(messages)
        common = max((shared_length(old, tokens) for old in previous), default=0)
        sys_end = len(render(messages[:1])) - len("\x01assistant\n\x03\x04")
        print("on" if enabled else "off", tag, "n", n, "hit", hit, "lcp", common, flush=True)
        assert out["message"]["content"] == "AAA" and n == len(tokens), (tag,n,len(tokens),out)
        assert 0 <= hit <= common, (tag,"hit beyond changed token",hit,common)
        if enabled and reuse:
            # Growth reuses the previous turn's assistant end, not the later one.
            prior = messages[:-3] if tag.endswith("-grow") else messages[:-1]
            end = len(render(prior)) - len("\x01assistant\n\x03\x04")
            assert end - sys_end >= 1024 and hit == end, (tag,"expected assistant boundary",end,hit)
        else:
            assert hit <= sys_end, (tag,"unexpected history reuse",hit,sys_end)
        if tag == "early-edit":
            assert hit == sys_end, (tag, "lost the active system snapshot", hit, sys_end)
        previous.append(tokens)
        rows[tag] = (n, out["message"], out["finish_reason"], usage["completion_tokens"])
    return rows


def server(exe, model, home, enabled, probe=exercise, *, require_reply_room=False, edit_window=None, document_tail=False,
           mixed_ane=None, document_pair=False, test_max=None, document_slots=None, document_parents=False,
           continuation=None, document_wave=False):
    home.mkdir()
    with socket.socket() as s:
        s.bind((HOST,0))
        port = s.getsockname()[1]
    args = [str(exe),"--profile","v5b","serve",str(model),"--model-name",MODEL,
            "--no-ane-share","--ane-models","off","--no-loop","--no-dflash","--mtp","off",
            "--no-pld","--kv-bits","8","--effort","none","--no-keep-warm","--max-seq","4096",
            "--host",HOST,"--port",str(port)]
    env = dict(HOME=str(home), PATH=os.defpath, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               MOMETAL_NO_TILE_CACHE="1", MOMETAL_NO_BINARCHIVE="1")
    if enabled:
        env["LUNAMICA_CHAT_PREFIX"] = "1"
    if require_reply_room:
        env["LUNAMICA_REQUIRE_REPLY_ROOM"] = "1"
    if edit_window is not None:
        args[args.index("--max-seq") + 1] = "16384"
        env.update(MM_NIGHT_TRACE="1", MM_NIGHT_YIELD="1", LUNAMICA_INTERACTIVE="1",
                   LUNAMICA_PROGRESS_YIELD="1", LUNAMICA_REPEAT_YIELD="1",
                   LUNAMICA_LATE_SHORT8="1", LUNAMICA_KV_WINDOW="1")
        if edit_window:
            env["LUNAMICA_EDIT_PREFIX"] = "1"
    if document_tail:
        env["LUNAMICA_DOCUMENT_TAIL"] = "1"
    if test_max is not None:
        args[args.index("--max-seq")+1] = str(test_max)
    if document_pair:
        env["LUNAMICA_DOCUMENT_PAIR"] = "1"
    if continuation is not None:
        env.update(LUNAMICA_MIXED_ANE_LONG="1",LUNAMICA_ANE_CONTINUATION=str(continuation))
    if document_wave:
        env["LUNAMICA_DOCUMENT_WAVE"] = "1"
    if document_parents:
        env["LUNAMICA_DOCUMENT_PARENTS"] = "1"
    if document_slots is not None:
        env["LUNAMICA_DOCUMENT_SLOTS"] = str(document_slots)
    if mixed_ane:
        packs, adapter = mixed_ane
        args[args.index("--kv-bits")+1] = "16"
        args[args.index("--ane-models")+1] = str(packs)
        env.update(LUNAMICA_MIXED_ANE="1", LUNAMICA_OUTPUT_PEFT=str(adapter),
                   MOMETAL_QWEN4_ANE_PROFILE="1")
    lsof = shutil.which("lsof")
    if not lsof:
        raise RuntimeError("lsof required to verify child listener")
    with (home/"server.log").open("wb") as log:
        proc = sp.Popen(args, cwd=home, env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT)
        try:
            deadline = time.monotonic()+60
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"early exit {proc.returncode}")
                r = sp.run([lsof,"-wnP","-a","-p",str(proc.pid),f"-iTCP:{port}","-sTCP:LISTEN","-Fpn"],
                           capture_output=True, text=True, timeout=5)
                lines = [x for x in r.stdout.splitlines() if x.startswith(("p","n"))]
                if r.returncode == 0 and lines == [f"p{proc.pid}",f"n{HOST}:{port}"]:
                    return probe(port, enabled)
                time.sleep(.15)
            raise RuntimeError("child did not listen on its loopback port")
        except Exception:
            print((home/"server.log").read_text(errors="replace")[-1800:],flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    exe = parser.parse_args().launcher.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="chat-prefix-") as root:
        base = Path(root)
        model = base/"model"
        fixture(model)
        off = server(exe, model, base/"off", False)
        on = server(exe, model, base/"on", True)
        assert off == on, [tag for tag in off if off[tag] != on.get(tag)]
        print(f"PASS {len(off)} paired prompts, output parity and snapshot bounds")


if __name__ == "__main__":
    main()
