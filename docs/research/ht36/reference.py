"""Optional isolated MLX-LM check for one pretokenized, synthetic Qwen Dense prompt."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def input_ids(stream, capacity):
    text = stream.read(2_000_001)
    if len(text) > 2_000_000:
        raise ValueError("prompt too large")
    ids = json.loads(text)
    if not isinstance(ids, list) or not 0 < len(ids) <= capacity:
        raise ValueError("expected a nonempty token array within the available window")
    if not all(type(t) is int and 0 <= t < 2**31 for t in ids):
        raise ValueError("invalid token")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-tokens", type=int, choices=(24, 160, 192), default=24)
    args = parser.parse_args()
    ids = input_ids(sys.stdin, 65536 - args.max_tokens)
    folder = args.folder.resolve(strict=True)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (cfg.get("model_type") not in ("qwen3_5", "qwen3_5_text") or cfg.get("model_file")
            or cfg.get("auto_map") or not any(folder.glob("*.safetensors"))):
        parser.error("expected a trusted local Qwen Dense reference")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    model, tok = mlx_lm.load(str(folder), tokenizer_config={"trust_remote_code": False},
                             trust_remote_code=False)
    mx.eval(model.parameters())
    width = model.layers[0].input_layernorm.weight.shape[0]
    if width != cfg.get("text_config", cfg)["hidden_size"]:
        parser.error("hidden dimension differs")
    vocab = cfg.get("text_config", cfg)["vocab_size"]
    if max(ids) >= vocab:
        parser.error("token outside vocabulary")
    sampler = make_sampler(temp=0.0)
    mx.synchronize()
    output = []
    first = last = None
    start = time.perf_counter()
    for step in mlx_lm.stream_generate(model, tok, prompt=ids, max_tokens=args.max_tokens,
                                       sampler=sampler):
        if step.text:
            last = time.perf_counter() - start
            if first is None:
                first = last
            output.append(step.text)
    if first is None:
        parser.error("no visible output")
    print(json.dumps(dict(text="".join(output), prompt_tokens=step.prompt_tokens,
                          generated=step.generation_tokens, end=step.finish_reason,
                          first_s=first, last_s=last), ensure_ascii=False))


if __name__ == "__main__":
    main()
