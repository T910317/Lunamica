# Model-free checks of the handoff protocol

These programs test the scheduling protocol and the snapshot retention rules without a model, Metal or Core ML. They run on Linux and macOS with g++ or clang++ (C++20). They are not part of CI or of `scripts/check-lunamica.sh`.

```sh
bash tests/protocol/run.sh            # about one minute, writes to build/protocol
bash tests/protocol/run.sh /tmp/out 45
```

No file in the checkout is modified. None of this replaces a run with a model.

## What is tested

`build.sh` copies the source text of `NightShortWait`, `NightTurn` and `night_handoff()` out of `src/server/server.cpp`, and `wait_for_inference()` out of `src/server/server_state.hpp`, with `awk`. The programs compile that text against a stub `ServerState`. A change to the scheduler is therefore picked up on the next build. If the markers that `awk` looks for are renamed, the build stops.

| Program | Checks | Passes when |
|---|---|---|
| `handoff_stress` | Several threads act as long requests, short requests, interactive guests and clients that disconnect. The model is entered by one thread at a time, each invitation admits at most one guest, every waiter counter returns to zero, and no invitation stays open. | The last line reads `double_guest=0 violations=0` and there is no `STALL` or `LEAK`. |
| `park_reload` | Which waiters learn about `reload_required` when the thread that holds `infer_mtx` never returns. Only built into `run.sh` when `wait_for_inference()` exists. | Exit 0 means the gap is present: a parked guest and a request that queued during an invitation stay blocked. Exit 2 means both were released. |
| `snapshot_ring_sim` | A model of the six-slot RAM snapshot ring for one long chat, short interjections and an occasional long document. It uses `select_capture_slot`, `avoid_parked`, `retain_snapshot`, `tag_checkpoint` and `retire_checkpoint` from `src/core`. | It prints how many chat turns re-read more than 4,096 tokens under the shipped rule and under a rule that demotes yield checkpoints. It is a model, not a measurement. |
| `ffi_fuzz` | The C++ reference rules in `short_handoff.hpp` against the Rust policy library, on random inputs biased towards boundaries and integer extremes. The debug library aborts on arithmetic overflow. | `mismatches=0`, no UBSan report and no Rust panic. |

## ThreadSanitizer

```sh
FORCE_PLAIN_LOCK=1 bash tests/protocol/build.sh . build/protocol-tsan tsan
build/protocol-tsan/handoff_stress_tsan 60 21
```

`FORCE_PLAIN_LOCK=1` keeps the scheduler text and locks with a plain `std::mutex`. GCC 13's ThreadSanitizer does not see `timed_mutex::try_lock_for()`. Without the flag it reports an unlock of an unlocked mutex and then a race on every field the lock protects. Those reports are false on Linux.

## Limits

- The stub model does no work. Timing, memory pressure and device faults are not modelled.
- `handoff_stress` covers the flags `PRUNE_CANCELLED`, `EARLY_CREDIT`, `TIMED_TEXT` and `OLDEST_GUEST`, and a run with none of them. Other flags only change values that the stub supplies.
- `snapshot_ring_sim` has no KV pages and no memory pressure. Confirm its result on a device with `MM_NIGHT_TRACE=1`.
