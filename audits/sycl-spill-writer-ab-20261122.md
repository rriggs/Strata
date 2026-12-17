# A/B: the SYCL SSD tier's background writer vs the synchronous write

Measured 2026-11-22 on diamond (Intel Arc Pro B70), a single GPU. Branch `sycl-spill-writer`
(BackgroundWriter ported to `engine/sycl`). Nothing committed.

## Setup

- Engine: built from the branch with the production recipe's own configure line
  (`-DSTRATA_SYCL_AOT=bmg-g31 -DSTRATA_ENABLE_SYCL=ON -DSTRATA_NATIVE_EXPERTS=ON
  -DSTRATA_GEOMETRY=flash_next`, icpx 2026.1 on Ubuntu 24.04), then run in the production
  runtime image `localhost/strata-sycl:0217-clean-20261121` with the new binary bind-mounted at
  `/opt/strata/strata`. `ldd` clean; `--help` shows `--conversation-spill-dir/-mib`.
- Model: Qwen3.8-Flash-Next, IQ3_S pack, `--max-context 524288`, `--kv int8`,
  `--kv-resident 32768`, `--spec 4`, `--batch 2`, no vision.
- Cache under test: `--conversation-cache-mib 8192 --conversation-cache-slots 1
  --conversation-spill-dir /var/tmp/strate --conversation-spill-mib 8192`. One slot is what
  makes each park evict the previous conversation; a parked image is 898 MiB at 7.5k tokens.
- Load: 3 conversations (A, B, C), 8 rounds, each request re-sends the whole conversation with
  one new short user turn, `temperature 0`, `max_tokens 24`. 24 requests per arm, same texts,
  same order, a fresh server per arm (one process start each, 50 s to ready).
- Arms: **W** the background writer (default); **S** `STRATA_SPILL_SYNC=1` (the serve thread
  writes, i.e. the code before this branch).
- Driver: `terminal/tools/spill_writer_ab.py` (urllib, wall clock per request, then the engine's
  own cache lines from its log).

## Result

| | W (writer) | S (sync) |
|---|---|---|
| turns | 24 | 24 |
| median turn | **1.084 s** | **1.698 s** |
| mean turn | 1.566 s | 2.038 s |
| min / max | 0.821 / 6.300 s | 1.066 / 6.297 s |
| spills logged | 22 | 22 |
| median spill time | 564 ms (off the serve thread) | 306 ms (on it) |
| "took ... back from the SSD writer, still in RAM" | **21** | 0 |
| "read ... back from the SSD tier" | 0 | 21 |

Paired per turn (same request id): **S is slower in 22 of 24 turns, median +514 ms, mean
+471 ms.** The max in both arms (6.3 s) is the first request of a conversation paying its 7.5k
token prefill; it is not part of the delta.

## What the numbers say

1. **The write leaves the request.** The median turn drops by 0.51 s, which is the order of the
   write itself (306 ms median on-thread, 564 ms in the writer because it runs at nice +10 and
   best-effort/lowest I/O priority and gives way to the request).
2. **The reuse in the same change matters as much as the writer.** In W, 21 of 24 turns took
   the conversation back from the writer while it was still in RAM, so no SSD read happened at
   all; in S every one of those turns read ~900 MiB back from disk. That is a second, larger
   saving that exists only because the writer holds the image until the serve thread reclaims
   it.
3. The writer is slower per file (564 vs 306 ms) by design. It costs a request nothing unless
   the conversation returns before the write finishes: the reuse path waits for the write in
   flight (`wait_idle`). Here returns came ~1 s later, so it never bit.

## Limits

- One box, one model, one shape, one cache size, 24 requests per arm. No soak.
- W's read-back path was never exercised, because the writer still held every conversation that
  came back (three conversations, one slot). A workload where a conversation returns minutes
  later would fall back to a real SSD read; that path is unchanged and untested here.
- `temperature 0`, empty replies at `max_tokens 24`: the measured cost is prefill, park,
  spill and restore, not decode.
- The binary is my build of the branch, not an image built by the production recipe; the runtime
  image and its oneAPI 2026.1 libraries are the production ones.
- `STRATA_SPILL_WRITER_MIB` was unset (unbounded); no "writing ... on this thread" fallback line
  appeared in either arm. Peak engine RSS at the end of W: 34.3 GB.

## Re-run on the main-based tree (engine 0.1.66)

The numbers above came from the `port-0217` tree. After the rebase onto `origin/main`
(branch `main-carried`, seven commits, see below), the same driver ran again from the
image built out of that tree, `localhost/strata-sycl:main-carried-20261122`, with the
engine's own binary rather than a bind-mounted one. Same shape: 3 conversations, one
cache slot, 8 rounds, 400 filler lines, 24 requests per arm, temperature 0.

| | W (writer) | S (sync) |
|---|---|---|
| median turn | **1.066 s** | **1.635 s** |
| mean | 1.486 s | 2.294 s |
| min / max | 0.839 / 4.604 s | 1.085 / 12.616 s |
| spills | 22, median 594 ms (off the serve thread) | 22, median 301 ms (on it) |
| took back from the writer, still in RAM | **21** | 0 |
| read back from the SSD tier | 0 | 21, median 374 ms |
| cap fallbacks | 0 | 0 |

Paired per turn: **S is slower in all 24**, median **+503 ms**, mean +808 ms. That is the
same effect as on `port-0217` (1.084 vs 1.698 s, 22 of 24, +514 ms), with the writer's
reuse hits costing nothing (`wait_idle` returned in 0 ms every time: the write had
finished before the conversation came back). The medians above average the two middle
values; the driver's own printout uses the upper one, 1.073 s and 1.658 s for these runs.

## The rest of the tree, on the same image

- **Mask, end to end.** `--batch` omitted (a mask needs the solo path), llguidance 1.9.1
  in the runtime: a schema asking for `{"city","unit"}` answered
  `{"city":"Paris","unit":"Celsius"}` and parsed; a schema whose only allowed value is
  `{"verdict":"ALPHA"}`, put to a "Answer YES or NO" prompt at temperature 0.9, answered
  `{"verdict":"ALPHA"}` -- the mask constraining tokens, not the model choosing to comply.
- **Tools with a `response_format`** on `/v1/chat/completions`: accepted, and the model's
  first turn was a valid `get_weather` tool call, not a 400. That is the #3800 semantic
  ("a tool call is not an answer") working on a main base.
- `--indexer-top-k` is in the binary and advertised in `--help`; the tier opened at
  `/var/tmp/strate/... up to 8192 MiB`.

## What was validated without the GPU

Full `terminal/serve` suite on the rebased tree: 2156 passed, 50 skipped, 11 failed. Five
of the eleven are `test_images` ordering flakes -- they pass 44/44 in isolation on both
trees -- and six (`test_internal_error_500` x5, `test_hy4_serve_e2e` x1) fail identically
on pristine `origin/main` in a separate worktree with the same venv. No regression.
`conversation_spill_test` 101 checks, 0 failed; `test_tmask_apply.sh` PASS;
`test_constrain` + `test_structured` 24 passed, 27 skipped, 58 subtests.


## Service

Both A/B windows ran with production stopped. After the second one, prod was restored on
port 8081 as `strata-sycl:0217-spillwriter-20261122` with the `0217clean` config, model
loaded, a chat completion served. The earlier note that prod is on `0217-clean-20261121`
is superseded: prod moved to the spillwriter image on 2026-11-22.

The test engine removed the stopped container's spill folder at start-up, as designed:
parked conversations are a cache, not persistence.