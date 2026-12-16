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

`lunamica-sim` replays a synthetic arrival trace under v5b, dual8 and off. It calls the backend's Rust admission and checkpoint functions and models one lock with FIFO waiting. Use the results to find ordering and starvation cases for hardware tests. All times are estimates from fixed rates, by default 2,965 prefill tokens/s and 60 decode tokens/s.

```bash
cargo run -p lunamica-sim --offline -- benchmarks/lunamica/traces/two-shorts.trace
cargo run -p lunamica-sim --offline -- my.trace --profile dual8 --prefill-tps 2965 --decode-tps 60 --json
```

The [sample traces](traces/) use three event types.

```text
TIME_MS arrive ID prompt=N limit=N [prefix=NAME:LEN] [branch=POS] [tools]
TIME_MS cancel ID
TIME_MS evict NAME
```

Use nondecreasing, finite, nonnegative times. Events at the same time run in file order before the next scheduling decision. IDs and prefix names use ASCII letters, digits, underscores and hyphens. Each arrival field may appear once. Prompt lengths must be positive 32-bit signed counts. Limits are nonnegative and capped at the signed 32-bit maximum. The simulator assumes the full output fits in context and runs to the limit. The first token comes from prefill, so only `limit - 1` further decode steps are charged for positive limits. A zero limit has no first token. The JSON option prints one object per profile per line. Times use milliseconds, with TTFT and latency measured from arrival.

The replay models Qwen4 text prefill with 6,144-row ANE triples, no disk cache and at most one handoff per host. Tool requests cannot host or receive a handoff. In dual8, any waiter or a recent late save can shorten the first span of an eligible tail. The second checkpoint requires a usable shared branch. The `checkpoints` list records policy checks relative to the uncached tail, excluding cancellation-only polls. Queued cancellations remove the request immediately. A running request checks cancellation between spans, before the final row of tails of at least 256 tokens, after a handoff and between single-token decode steps.

`prefix=NAME:LEN` declares a common token sequence up to LEN. A hit requires a saved position within that sequence and strictly before the new prompt ends. Matching queued readers can trigger a shared cut. `branch=POS` overrides the inferred match with an absolute cut for a queued peer long enough to share it. It does not create a waiter or name a cache entry. `evict` discards all saved positions for the named prefix. The off profile assumes no prefix reuse.

The replay assumes successful saves and exact host restoration even if a named entry is evicted during a handoff. It omits lock races, the 8 ms peer wait, the 2 s invitation timeout, memory pressure, live-state reuse, snapshot costs, speculative batching and early stop tokens. It does not measure model speed or answer quality.
