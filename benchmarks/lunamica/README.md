# Synthetic replay on Apple Silicon

For the mixed 6/8-bit Heretic experiments, see [HT33](../../docs/research/ht33/README.md). The offline reports in that section only read the checked-in synthetic evidence. They do not send requests to an inference endpoint.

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

## Staggered short requests during cold prefill

Recompute the synthetic 32K pair offline from the repository root.

```bash
python3 -B benchmarks/lunamica/staggered.py docs/research/ht03/late.json
python3 -B benchmarks/lunamica/test_staggered.py
```

The reduced fixture contains nine requests per variant, including the long one.
The workload generator in `staggered.py` reconstructs the exact request bodies
for the digest check. Arrival times are relative to the start of the long
request. The scorer rejects a missing sample, a different body or an arrival
offset more than 250 ms from the intended time. The tolerance is a replay
check. The 30 second target is scored after waiting for each response, so
the late answers remain visible. Worst time includes failed responses.
Read `long_ok` separately to check cold input length and the long answer.

For a new hardware replay, start a fresh, dedicated server for each variant.
This pair used commit `664462c34886605abebe80401db79703efeb9cef` and the same
binary, weights and PEFT. Enable `LUNAMICA_SHORT3`, `LUNAMICA_EXTRA_SHORT`,
`LUNAMICA_CHAT_PREFIX` and `LUNAMICA_REPEAT_YIELD` with value 1. Compare
`LUNAMICA_LATE_SHORT8=0` (three) with `LUNAMICA_LATE_SHORT8=1` (eight).
Run the long request and schedule each short request independently using the
offsets from `workload()`. Keep the first response, finish reason, number
of stream terminators, model check, HTTP status, prompt and cached counts,
elapsed seconds, start offset and SHA-256 of the sorted JSON payload.
The short prompts request exact digits. A different tokenizer, cache hit,
longer job or different concurrency pattern needs its own experiment.

## HT05 mixed requests

Run the offline replay with
`python3 benchmarks/lunamica/interactive.py docs/research/ht05/burst.json`.
The fixture contains synthetic responses and timing only. A row finishing
before the host still needs a separate correctness check. Keep the full set
of rows even if a tool or answer is wrong. Report both the last guest and
the last completion including the host.

For a live run, start an isolated Qwen4 server with v5b, no speculative
decoding or disk cache, and the flags in the HT05 experiment log. Set
`LUNAMICA_INTERACTIVE` to 1 or 0 before each restart. Submit the first body
in `interactive.workload()`, wait 0.53 seconds and submit the next eight
concurrently, then run the last request only after the batch finishes.
Times are seconds from the client, with arrival relative to the first send.
Use a fresh server per condition, and keep both repetitions.

The separate `interactive_smoke.py` test needs a fresh server with the
feature on, MM_NIGHT_TRACE=1 and a dedicated stderr log. It requires
exact RAM restoration, one stream terminator, an intervening heartbeat
and an exact digit-only host answer. Run it only on the isolated alias
using `--confirm-isolated --engine-log PATH`. A cache miss with correct
replay still fails the exact restoration check. Markdown around the
digits fails the formatting check. Inspect all checks in the JSON report.
The program exits nonzero if any check fails.

### HT06 paired long prefill

Run `python3 -B benchmarks/lunamica/prefill_limit.py` to check the reduced
synthetic traces offline. Run `python3 -B -m unittest discover -s benchmarks/lunamica`
for the counterexamples. Neither command starts a server. Reconstruct the
payloads with `prefill_limit.workload()`. The fixture contains synthetic
text and tool arguments only. It never executes a tool.

For a matched live pair use two successive, isolated starts of the same HT05
interactive configuration with the HT06 binary. Keep the original mixed
weights, adapter, KV8 and 196608 limit. Set `LUNAMICA_Q8_PREFILL=0` then
`1`, leaving profiling off. Send the first request at time zero and the
nine guests at offsets in `ARRIVALS` using separate connections. Wait for
all ten completions before testing overflow and recovery in order. Record
elapsed seconds on a shared monotonic clock. Measure the first content
or tool delta separately from headers and SSE comments. A nonstreaming
request only has a completion time. Keep the exact untrimmed reply and
the original tool argument string. Each body hash uses SHA-256 over
`json.dumps(payload, sort_keys=True).encode()`. The checker rejects missing
requests, arrivals outside 150 ms of schedule and late starts after the
host completes. It withholds effective input rate for cache hits or failed
answers. That rate includes the pauses spent serving guests.

### HT07 progress and parked requests

Use `python3 -B benchmarks/lunamica/prefill_limit.py docs/research/ht07/limit.json`
to replay both HT07 traces offline. Keep the HT06 Q8 optimization on for
both runs. Set `LUNAMICA_PROGRESS_YIELD` to 0 then 1. Use the same nine
arrival offsets as HT06. This switch requires repeated late short handoffs.
Previously cached positions and earlier explicit cuts do not earn more
invitations. Measure host time as well as how many guests finish early.

For the separate snapshot experiment, keep progress enabled and vary
`LUNAMICA_HOLD_PARKED` between 0 and 1. Use the isolated model alias with
the same options, a fresh process per arm, and empty disk caches. Before
the interactive smoke test, fill the RAM ring. Submit five consecutive
prompts of 4681 tokens. For each, submit one 40-token short request about
420 ms after the host starts and verify that the server logs one successful
handoff. Use unrelated prefixes. The five prompts each leave a high-priority
checkpoint in the six-slot ring. Then run the original smoke workload, keep
the digit-only check intact and immediately repeat its long input to check
reuse. A failed digit-only answer is still a failure even if RAM restoration
succeeds. Keep partial and missing restorations and record the longest gap
between content deltas, excluding SSE comments. The hold never blocks
memory-pressure shedding or a higher-priority checkpoint.

### HT08 per-request output controls

Run `python3 -B tests/ht01/prose.py build/lunamica` on Metal. This uses
synthetic weights. Check the actual model independently on an isolated server.
Use ordinary Qwen4 text chat with reasoning disabled. Omit images, tools,
tool history (including null tool metadata), and structured output fields.
Choose at most one of the following extensions per request.

- `"lunamica_digits": 6` requests exactly six ASCII digits. The width is
  an integer from 1 to 128. Leave at least that many tokens in both the
  generation budget and context. Omit stop fields. Only use this when the
  application already knows the answer exists and knows its width. A valid
  string can be wrong. This mode cannot abstain.
- `"lunamica_prose": {"latin_penalty": 0, "discourage_chars": "适", "char_penalty": 6}`
  gives a soft penalty to tokens containing a complete listed character.
  The paired fields accept a nonempty UTF-8 string of at most 4096 bytes
  and a finite penalty from 0 to 20. The larger of the two penalties applies.
  Exempt pieces in a keep list take precedence. Split byte sequences and
  context-dependent spelling remain possible. Leave these options off for
  code, quotations and unknown content.

For the adapter, a selected room, `taiwan_chars=True` on construction and
`pure_prose=True` on the host call to `prepare` are all required to add
the character preference. No client payload flag enables it automatically.
Compare raw replies with identical prompts, report per-field accuracy as
well as syntax, and retain failed responses. Do not trim output when
checking exact values. Older binaries may silently ignore unknown fields.

## Model-free scheduling replay

`lunamica-sim` replays a synthetic arrival trace under `v5b`, `dual8`, `off` and `local`. It calls the backend's Rust admission and checkpoint functions and models one lock that waiters get in arrival order, or in a seeded arbitrary order. Use the results to find ordering and starvation cases for hardware tests. All times are estimates from fixed rates, by default 2,965 prefill tokens/s and 60 decode tokens/s.

```bash
cargo run -p lunamica-sim --offline -- benchmarks/lunamica/traces/two-shorts.trace
cargo run -p lunamica-sim --offline -- my.trace --profile dual8 --prefill-tps 2965 --decode-tps 60 --json
cargo run -p lunamica-sim --offline -- benchmarks/lunamica/traces/steady-shorts.trace --seeds 1000
cargo run -p lunamica-sim --offline -- benchmarks/lunamica/traces/local-parked.trace --profile local
```

The [sample traces](traces/) use three event types.

```text
TIME_MS arrive ID prompt=N limit=N [prefix=NAME:LEN] [branch=POS] [tools]
TIME_MS cancel ID
TIME_MS evict NAME
```

Use nondecreasing, finite, nonnegative times. Events at the same time run in file order before the next scheduling decision. IDs and prefix names use ASCII letters, digits, underscores and hyphens. Each arrival field may appear once. Prompt lengths must be positive 32-bit signed counts. Limits are nonnegative and capped at the signed 32-bit maximum. The simulator assumes the full output fits in context and runs to the limit. The first token comes from prefill, so only `limit - 1` further decode steps are charged for positive limits. A zero limit has no first token. The JSON option prints one object per profile per line. Times use milliseconds, with TTFT and latency measured from arrival.

For `v5b`, `dual8` and `off`, the replay models Qwen4 text prefill with 6,144-row ANE triples, no disk cache and at most one handoff per host. Tool requests cannot host or receive a handoff. In `dual8`, any waiter or a recent late save can shorten the first span of an eligible tail. The second checkpoint requires a usable shared branch. The `checkpoints` list records policy checks relative to the uncached tail, excluding cancellation-only polls. Queued cancellations remove the request immediately. A running request checks cancellation between spans, before the final row of tails of at least 256 tokens, after a handoff and between single-token decode steps.

The `local` profile replays the scheduling that `lunamica local` turns on outside baseline mode (`LUNAMICA_SHORT3`, `EXTRA_SHORT`, `LATE_SHORT8`, `REPEAT_YIELD`, `PROGRESS_YIELD`, `BURST`, `INTERACTIVE`, `TIMED_TEXT`, `LONG_QUEUE`, `MIXED_DRAIN`, `MIXED_SPARE`, `EARLY_CREDIT`, `LAST_LOAN`, `HOLD_PARKED`, `PRUNE_CANCELLED` and `TOOL_YIELD`). It calls 19 policy functions from `crates/policy`, mirroring `ProgressWindow` (`grant`, `recheck`, `advance`, `retry`, `sweep_due`), `bounded_handoffs`, `ticket_matches`, `luna_park_v2` and `luna_tool_turn_v1`: up to 7 handoffs per cut, repeated yield rounds, priority-before-interactive queues, tool hosts and guests, burst/backlog/spare/drain/last-loan budgets, and metered interactive guests that park at 112 tokens or when their loan expires and rejoin the queue. `yielded` / `yielded_ms` and `most yielded` / `most_yielded_ms` accumulate pause time across all rounds, and `parked_ms` / `longest parked wait` / `longest_parked_wait` / `longest_parked_wait_ms` report how long a parked guest waited for the lock. `v5b`, `dual8` and `off` still call only `luna_first_v1`, `luna_second_v1` and `luna_short_v1` and keep the single-handoff model. The `local` profile still omits `TOOL_PREFIX`/`TOOL_SPAN`/`COLD_GUEST` implicit system cuts, and leaves `OLDEST_GUEST`/`ADVANCE_TURNS` off (matching `lunamica local`).

The server's lock is a `std::timed_mutex` that waiters retry every 500 ms, so arrival order is not guaranteed. `--seed N` lets any waiter have the lock next, and any waiting eligible guest take a handoff, in an order fixed by N. `--seeds N` replays seeds 0 to N-1 and prints the one in which a request is queued longest before its first turn. The result is a counter-example that `--seed` reproduces. It is neither an upper bound nor a likelihood, because the real order depends on the platform and on timing.

`prefix=NAME:LEN` declares a common token sequence up to LEN. A hit requires a saved position within that sequence and strictly before the new prompt ends. Matching queued readers can trigger a shared cut. `branch=POS` overrides the inferred match with an absolute cut for a queued peer long enough to share it. It does not create a waiter or name a cache entry. `evict` discards all saved positions for the named prefix. The off profile assumes no prefix reuse.

The replay assumes successful saves and exact host restoration even if a named entry is evicted during a handoff. It omits lock races, the 8 ms peer wait, the 2 s invitation timeout, memory pressure, live-state reuse, snapshot costs, speculative batching and early stop tokens. It does not measure model speed or answer quality.
