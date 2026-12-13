# Synthetic replay on Apple Silicon

Uses Python 3.10+ and the standard library. Never point this workload at production. The client expects a dedicated loopback server on port 52942 with the model alias below. The launcher does not stop any existing services. Use a clean process per variant per iteration. Set MODEL, DRAFT and ANE to local model, draft and compatible precompiled Core ML directories. No weights are included.

Before starting a server, check for other inference processes and shared memory consumers.

```bash
mkdir -p artifacts
python3 scripts/preflight.py --require-empty-lms > artifacts/before.json
```

The optional gate fails when LM Studio reports loaded models, its status is unknown, or process inspection fails. Omit the flag for inventory only on machines without LM Studio. Review the local output manually. It includes process names, identifiers, CPU snapshots, listening ports and counts of likely model files. A listening port does not establish that a model is active. Open files do not capture all GPU allocations. Inspect long-lived MLX or speech services separately. Keep the inventory private. Recheck at the end and annotate any competing jobs during each run. The script never unloads or stops services.

| Tag | Build | Policy |
|---|---|---|
| A | Unmodified MoMetal at afdfa90d736e86aa61b08210e5989818dd958982 | No MM_NIGHT flags |
| B | Historical v5b at 8aa3440696f98d89e0c5bc182554bb8fa59875dc | C++ flags below |
| C | Lunamica | Rust profile v5b |
| D | Lunamica | Experimental dual8, timing suite only |

Start the server in its own shell. For A point BACKEND to the upstream mometal binary. For B point it at the v5b binary. For C and D use build/lunamica. Run with a clean environment free of unrelated MOMETAL_* or MM_NIGHT_* overrides.

```bash
set -eu
: "${TAG:?}" "${BACKEND:?}" "${MODEL:?}" "${DRAFT:?}" "${ANE:?}"
case "$TAG" in
  A) set -- ;;
  B) export MM_NIGHT_SHARED=1 MM_NIGHT_REPLAY=0 MM_NIGHT_LATE=1 MM_NIGHT_AUTO=1 MM_NIGHT_YIELD=1 MM_NIGHT_BOTH=1 MM_NIGHT_TRACE=1
     set -- ;;
  C) export MM_NIGHT_TRACE=1
     set -- --profile v5b ;;
  D) export MM_NIGHT_TRACE=1
     set -- --profile dual8 ;;
  *) exit 2 ;;
esac
"$BACKEND" "$@" serve "$MODEL" --model-name max/qwen4-lab \
  --no-ane-share --ane-models "$ANE" --no-loop --kv-bits 8 \
  --dflash "$DRAFT" --effort none --no-keep-warm --host 127.0.0.1 --port 52942
```

In another shell from the repository root, run one command per fresh server. Stop only that server after the client finishes. The output directory must be new. Keep the machine idle between jobs. The original lab used a separate power sampler around single requests. This portable client replays the same prompts without requiring IOReport.

```bash
python3 benchmarks/lunamica/runner.py C 0 --out artifacts/abc/C0
# Separate timing study, outside the 15-run comparison
python3 benchmarks/lunamica/runner.py D 0 --suite timing --out artifacts/timing/D0
```

Repeat A/B/C with zero-based iteration and order CBA, BAC, ACB, CAB, BCA. Use the same 4-bit weights, draft, system settings and machine for all 15 launches. The input digest is fixed by the offline unit test. SHA values identify the input text or message list, not the complete HTTP or model configuration. Save the commit SHA, actual flags and binary hash separately.

```bash
python3 benchmarks/lunamica/report.py artifacts/abc/*
python3 -m unittest discover -s benchmarks/lunamica
```

Each launch has one warm-up, cold and repeated retrieval, a 224-token Traditional Chinese sample, four independent requests, eight staggered requests, eight reverse-order follow-ups, and eight altered requests with one short interrupt. Each tag has 155 machine-checkable responses and five capped speed samples. The timing suite also tests a 1.05-second arrival and a changed input length. Eight clients do not imply eight simultaneous GPU decodes. An 8,217-token hit count measures complete shared-prefix reuse on this tokenizer and prompt only. The mock test validates the scoring pipeline, not inference.

## Model-free scheduling replay

`lunamica-sim` replays an arrival trace against the same Rust decision functions the backend links, under v5b, dual8 and off. It follows the native order at the level of whole prefill spans: one model lock, FIFO waiting, 6,144-row triples, at most one short-request handoff per long prefill, the dual8 first and second checkpoints, cancellation checked only at span boundaries and after a handoff, and named shared prefixes that an `evict` event removes. Durations come from fixed rates (default 2,965 prefill tok/s and 60 decode tok/s). It reports per-request start, time to first token, latency, handoff pauses and the slowest request. Use it for ordering and starvation counter-examples only. It is a test double and never a model measurement.

```bash
cargo run -p lunamica-sim --offline -- benchmarks/lunamica/traces/two-shorts.trace
cargo run -p lunamica-sim --offline -- my.trace --profile dual8 --prefill-tps 2965 --decode-tps 60 --json
```

Trace lines are `TIME_MS arrive ID prompt=N limit=N [prefix=NAME:LEN] [branch=POS] [tools]`, `TIME_MS cancel ID` and `TIME_MS evict NAME`. Times must not decrease. Not modelled: the 2-second handoff timeout, snapshot restore rewinding before the checkpoint, prefill pairs below 4,096 rows, decode batching, the late-branch save cost and any prefix reuse in off (treated as none). Samples are in [traces](traces/).
