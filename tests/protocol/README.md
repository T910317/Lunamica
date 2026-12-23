# Model-free checks of the handoff protocol

These programs test the scheduling protocol and the snapshot retention rules without a model, Metal or Core ML. They are written for Linux and macOS with g++ or clang++ (C++20). They were developed on Linux. `server_stress`, `handoff_stress` and `park_reload` have also been run on macOS 15 on an Intel runner, see [On macOS](#on-macos). None of them has been run on Apple Silicon. They are not part of CI or of `scripts/check-lunamica.sh`.

```sh
bash tests/protocol/run.sh            # about two minutes, writes to build/protocol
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
| `server_stress` | The five host sources as they are, with a stub in place of the model, serve concurrent clients on a loopback port: long streamed documents, short turns with and without a tool, clients that hang up mid-stream, `/v1/messages`, status endpoints, silent and half-sent connections, then `SIGTERM` with requests in flight. The switches of `lunamica local` are exported unless `plain` is given. Built by `build_server_stress.sh`, with the Rust policy library when `cargo` is present. | The last line reads `server_stress: PASS`: no request waited 30 s, no stream ended without its terminal event, no connection was refused while serving, and every reply before shutdown was a 200. |
| `ffi_fuzz` | The C++ reference rules in `short_handoff.hpp` against the Rust policy library, on random inputs biased towards boundaries and integer extremes. The debug library aborts on arithmetic overflow. | `mismatches=0`, no UBSan report and no Rust panic. |

## ThreadSanitizer

```sh
FORCE_PLAIN_LOCK=1 bash tests/protocol/build.sh . build/protocol-tsan tsan
build/protocol-tsan/handoff_stress_tsan 60 21
```

`FORCE_PLAIN_LOCK=1` keeps the scheduler text and locks with a plain `std::mutex`. GCC 13's ThreadSanitizer does not see `timed_mutex::try_lock_for()`. Without the flag it reports an unlock of an unlocked mutex and then a race on every field the lock protects. Those reports are false on Linux.

`server_stress` runs the real lock. Build it with clang++, whose runtime intercepts `pthread_mutex_clocklock` (checked with clang 18):

```sh
bash tests/protocol/build_server_stress.sh . build/protocol-tsan tsan
build/protocol-tsan/server_stress_tsan 75                  # short requests interrupt long prefills
build/protocol-tsan/server_stress_tsan 75 shorts=20        # more than eight requests waiting
build/protocol-tsan/server_stress_tsan 45 plain shorts=8   # without the `lunamica local` switches
build/protocol-tsan/server_stress_tsan 60 shorts=1 sparse  # keep-warm pings between requests
build/protocol-tsan/server_stress_tsan 5 control           # must report a data race: exit 66 on Linux, abort (134) on macOS
```

Run `control` first. It reads one field of the stub without the model lock. If ThreadSanitizer stays silent there, a clean run of the other lines proves nothing. The last two lines of each run show how often the stub yielded a prefill, restored a snapshot and was pinged, so a run that never reached the handoff is visible.

Each line of the tally ends with the slowest request of its kind, and a request that got no reply in 30 s is listed with the time it began. `slow=N` multiplies the stub's simulated work.

On Linux the accept loop takes the `poll` branch. The `kqueue` branch only runs on macOS.

## On macOS

`verify/mac_verify.sh <step>` wraps the lines above for a Mac, with the expectations checked by the script. It also runs on Linux as a dry run.

```sh
bash tests/protocol/verify/mac_verify.sh build
bash tests/protocol/verify/mac_verify.sh control
bash tests/protocol/verify/mac_verify.sh stress default 75
bash tests/protocol/verify/mac_verify.sh slots       # needs sudo once, for two more loopback addresses
bash tests/protocol/verify/mac_verify.sh handoff
```

`slots` starts the server and runs three clients against the connection slots. `silent.py` fills every slot with silent connections from one address and expects a second address to be served. `keepalive.py` lets a keep-alive connection go idle, takes every slot from another address, and expects the idle connection to be served when it sends its next request. `churn.py` keeps reopening silent connections from one address while another address sends ordinary requests. `ctest` runs the `lunamica_*` tests under the CI configuration and needs Apple Silicon, because the project does not build for x86_64.

On 2026-12-23 these ran on GitHub's `macos-15-intel` runner (macOS 15.8.3, Apple clang 17). `slots`, `handoff` and three of the four `stress` lines passed with no ThreadSanitizer report. The `shorts=20` line failed: some requests got no reply in 30 s. That is issue 44.

The `shorts=20` line also ran on GitHub's Apple Silicon runner (`macos-15`, arm64) that day. It failed the same way, with waits of up to 75 s in a 75 s round. There ThreadSanitizer reported a data race in about one round in four and ended those runs with 134. Every report was the same. A connection thread writes `errno` in `parse_strict_u64_dec` (`http_codec.hpp`), and the earlier access is a read of `errno` in `send_all_timeout` by an SSE writer thread that has already finished. `errno` belongs to one thread and the reader is gone, so the two never share it. It reads as the record of a finished thread surviving on memory that a new thread took over; ThreadSanitizer's own code was not consulted. The report did not appear on the Intel runner or on Linux. A run that ends with 134 and shows only this report is not a finding. `trace` prints the first report so that it can be told apart.

## Issue 44

With the `lunamica local` switches on, a request that meets an open invitation waits with `lock()`, while first-time waiters poll with `try_lock_for(500 ms)`. On macOS the `lock()` side of a `std::timed_mutex` can be passed over for tens of seconds.

```sh
bash tests/protocol/verify/mac_verify.sh lock-order                  # the mutex alone, no server code
bash tests/protocol/verify/mac_verify.sh build-probe
bash tests/protocol/verify/mac_verify.sh trace r1 probe-tsan 75 shorts=20
```

`lock-order` builds `verify/lock_order.cpp`: eight threads wait with `lock()`, sixteen poll, each turn holds the lock for 30 ms. On Linux every thread gets the same number of turns. On the Intel runner the `lock()` threads got 3 to 49 turns in 30 s and waited up to 31 s. On the Apple Silicon runner they got 3 to 42 turns and waited up to 31 s.

`build-probe` applies `verify/issue44_probe.patch` to `src/server/server.cpp` for the build and reverts it. The patch adds one `[probe44]` line per request: how long it waited, when it first held the lock, how long it was sent back, and how often it took the lock only to check and wait again. It changes no behaviour. `trace` prints those lines with the tally. On macOS it also samples the process after 45 s, which pauses it for about two seconds; `MAC_VERIFY_NO_SAMPLE=1` turns that off.

To compare with a checkout that hands out the model lock in arrival order (`src/server/turn_mutex.hpp`):

```sh
bash tests/protocol/verify/mac_verify.sh build-fixed ../checkout-with-the-lock
bash tests/protocol/verify/mac_verify.sh lock-order-fixed
bash tests/protocol/verify/mac_verify.sh trace r2 fixed-tsan 75 shorts=20
```

## Limits

- The stub model does no work. Timing, memory pressure and device faults are not modelled.
- The stub of `server_stress` keeps six snapshots, drops the oldest and never fails. It answers every prompt with the same token, so tool calls are never parsed and reasoning is off. The disk cache, images, MTP and DFlash are not reached.
- `handoff_stress` covers the flags `PRUNE_CANCELLED`, `EARLY_CREDIT`, `TIMED_TEXT` and `OLDEST_GUEST`, and a run with none of them. Other flags only change values that the stub supplies.
- `snapshot_ring_sim` has no KV pages and no memory pressure. Confirm its result on a device with `MM_NIGHT_TRACE=1`.
