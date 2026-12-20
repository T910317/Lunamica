"""Offline MLX-LM counterpart to ht36_gemma. Read JSON lines from stdin."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def reference(folder):
    start = perf_counter()
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.generate import generate_step, generation_stream

    model, tok = load(
        str(folder), tokenizer_config={"trust_remote_code": False}, trust_remote_code=False
    )
    mx.eval(model.parameters())
    mx.synchronize()
    eos = sorted(tok.eos_token_ids)
    size = sum(x.nbytes for _, x in tree_flatten(model.parameters()))
    print(json.dumps(dict(ready=perf_counter() - start, bytes=size, eos=eos)), flush=True)

    def run(request):
        t0 = perf_counter()
        limit = request["max_tokens"]
        if ("ids" in request) == ("messages" in request):
            raise ValueError("supply ids or messages")
        if "ids" in request:
            ids = request["ids"]
            rendered = tok.decode(ids, skip_special_tokens=False)
        else:
            messages = request["messages"]
            if any(set(m) != {"role", "content"} or not isinstance(m["content"], str)
                   for m in messages):
                raise ValueError("expected role and text only")
            ids = tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
            ids = list(getattr(ids, "input_ids", ids))
        if (not ids or type(limit) is not int or not 0 < limit <= 65536 - len(ids)
                or any(type(i) is not int or not 0 <= i < 262144 for i in ids)):
            raise ValueError("invalid input IDs or length")
        encoded = perf_counter() - t0
        outputs, times = [], []
        visible = None
        iterator = generate_step(mx.array(ids), model, max_tokens=limit, prefill_step_size=2048)
        try:
            for token, _ in iterator:
                # generate_step has made this ID available on the host. It
                # can already have queued the next step, unlike sync forward().
                times.append(perf_counter() - t0)
                outputs.append(token)
                if token in eos:
                    break
                if visible is None:
                    piece = tok.decode(outputs, skip_special_tokens=True)
                    if piece and not piece.endswith("\ufffd"):
                        visible = perf_counter() - t0
        finally:
            iterator.close()
            mx.synchronize(generation_stream)
        text = tok.decode(outputs, skip_special_tokens=True)
        done = perf_counter() - t0
        if "messages" in request:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        return dict(input=ids, output=outputs, rendered=rendered, stop="eos" if outputs[-1] in eos else "length",
                    hits=0, text=text, times=times, visible=visible, encoded=encoded, done=done)

    for line in sys.stdin:
        print(json.dumps(run(json.loads(line)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        raise SystemExit("usage: ht36_gemma_ref.py LOCAL_MODEL_DIRECTORY")
    model_dir = Path(sys.argv[1]).resolve(strict=True)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "gemma4" or config.get("auto_map") or config.get("model_file"):
        raise SystemExit("expected a local Gemma 4 export without custom code")
    reference(model_dir)
