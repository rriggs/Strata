# Plan: lomina #48 (BATCH_CYCLE) and #67 (MARKER_HOLD)

Status: proposed. Nothing built, nothing deployed.
Source patches: `lomolabs/lomina` `29494b72` (#48) and `938402e2` (#67), 2026-11-30.
Our tree: `engine/sycl` (the DPCT port of Strata). Their tree: CUDA, a fork of the same engine.

## Decision summary

| item | take? | why |
|---|---|---|
| #48 `LAMINA_BATCH_CYCLE` | **yes, port — but measure the draft share first** | our batch loop has exactly the serialization it removes: per-slot drafts run one after another after the commit. The architecture already supports the overlap (per-slot drafters, per-drafter queues, one commit graph per window). See "Measured size of the win" below: the target is real but the recoverable slice is ~3% at two slots. |
| #67 `LAMINA_MARKER_HOLD` | **gate, likely no** | it fixes a loop created by *their* `literal_markers` server feature, which we do not implement. 0 occurrences of literal stop-marker text in 14 TEB artifacts. Port only if we add literal markers or see the loop. |

#48 is worth doing only if we intend to serve two conversations at once. At c=1 it does nothing, by construction. **That condition is met in practice**: two agents, or one agent plus a subagent, routinely occupy both slots, so the target workload is real and this is not speculative.

## Measured size of the win (two slots busy)

The engine already prints a per-window breakdown to stderr after a burst goes idle (`generate.cpp:10083`, 58 such lines in the current prod log). Recent lines with both slots active, avg ~2 rows/window:

```
31.5 ms/window = run 29.1 (GPU-reach wait 16.5 + CPU experts 10.0) + commit 0.75-1.3 + emit 1.6-2.7
37.99 ms/window = run 34.16 (GPU-reach wait 31.14 + CPU experts 5.44) + commit 1.24 + emit 2.60
```

- The per-slot drafts sit **inside `emit`** (the `slot_mtp[b]->draft(...)` call at :10068 is between `w2` and the `bt_emit` accumulation at :10078).
- The commit is **0.7–1.3 ms**, and it is already one submit for the whole window.
- So the overlap can recover at most `min(draft, commit)` ≈ **1 ms of a ~31.5 ms window ≈ 3%** at two slots. Their 1 ms/slot/cycle was measured at four slots on CUDA; at two slots we are already lean.
- The dominant terms are elsewhere: GPU-reach wait 16.5–31 ms and CPU experts 5–12 ms. If the goal is throughput with two agents, those are the targets, not this patch.

Consequence for sequencing: **the timer is optional, not a prerequisite.** The bound above already caps the win at `commit` ≈ 1 ms/window (~3%), so a `bt_draft` timer would only say whether it is 1% or 3% — and it costs a full engine rebuild to add. Measure it only if we decide to take #48 anyway; do not spend a rebuild to decide.

**Correction on `--batch-groups`** (it was floated as the bigger lever for two agents): it cannot run here. `generate.cpp:4456` forces `batch_groups = 1` unless the config has a layer split (`stages` non-empty), and prod is a single B70 with no split. So the pipelined path is unavailable on this host and is not a candidate. What remains available against the 16.5–31 ms GPU-reach wait on one GPU is configuration, not code: expert-cache residency (12,494 of 24,576 experts today), `--pcie-frac`, `--pool-workers`, and `--kv-resident`. Those are measurable from the same log lines without a rebuild.

---

# Item A: #48 BATCH_CYCLE

## What their patch changes

Between two verify windows the engine (a) commits each slot's accepted rows and (b) drafts each slot's next proposals. Off, both are serial per slot, each ending in a wait. On:

1. decide which slots continue (same test the loop uses),
2. start every continuing slot's draft (`draft_launch`: row copy + round on the drafter's own stream, no wait),
3. commit once for all slots (`Verifier::set_batch_cycle`),
4. take the drafts in slot order (`draft_collect`).

`MtpDrafter::draft` becomes exactly `draft_launch` then `draft_collect`, so nothing else has to change.

Their stated cost: ~1 ms of host+GPU latency per slot per cycle at four slots, showing up as a smaller `gap` in `LAMINA_BATCH_STATS`.

## Where we are today

| concern | our code | state |
|---|---|---|
| per-slot drafters | `std::vector<std::unique_ptr<MtpDrafter>> slot_mtp` (`src/program/generate.cpp:4556`) | one drafter per slot, created at :4586 |
| drafter stream | `MtpDrafter::stream()` returns `cs_` (`include/strata/core/mtp.hpp:96`) | **each drafter already owns a queue** |
| one-phase draft | `bool draft(T, tokens, p, a, drafts, err, ...)` (`mtp.hpp:101`) | blocks until proposals exist, no split |
| draft call site | `slot_mtp[b]->draft(2, outb + first[t], ...)` (`generate.cpp:10068`), inside the per-slot loop after the commit | serial, one slot at a time |
| commit | `ver.commit_slot_prefixes(keep.data(), err)` (`generate.cpp:10031` → `src/core/verify.cpp:3985`) | **already one graph exec for the whole window** (`commit_bm_[bkey(...)]`), staging written into `h_commitb_` per slot |
| batch tests | none for the batch step; only `dflash2_*_test.cpp` | gap: we cannot prove "same tokens" without building the harness |

Two facts make this cheap here, and they are the reason I would take it at all: the commit is already a single window-wide submission (not per slot), and the drafters are already independent objects with their own queues. The serialization is purely the order of calls in `generate.cpp`, plus `draft()` hiding its two halves.

## Design

1. **Split the drafter** (`include/strata/core/mtp.hpp`, `src/core/mtp.cpp`)
   - `bool draft_launch(int T, const int32_t* tokens, int64_t p, int a, std::string& err, const void* rows_src = nullptr, void* rows_dst = nullptr, size_t rows_bytes = 0)` — sets mrope table and chain limit, copies the window rows (if given) onto the drafter's queue, submits the round graph, returns without waiting.
   - `bool draft_collect(int32_t* drafts, std::string& err, float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr, int* n_kept = nullptr)` — waits, runs the chain steps, writes outputs.
   - `bool draft(...) { return draft_launch(...) && draft_collect(...); }` — one-phase behaviour preserved byte for byte; assert it in a test.
   - `pending_`/`pend_p_`/`pend_a_` members so a collect must match its launch, and a launch never starts twice.

2. **Commit without a per-slot wait** (`src/core/verify.cpp`)
   - Add `set_batch_cycle(bool)` / `batch_cycle_` and, where the staging is host-written per slot, give each slot its own pinned block (`h_commit_cycle_`, `[n_keep, last_row, pos_0..pos_{max_t-1}]` per slot) so the host no longer rewrites one block that the previous copy may still be reading.
   - Keep the same kernels, same order, one submit.

3. **Reorder the loop** (`src/program/generate.cpp`, around :10027–:10080`)
   - Compute `keep` as now.
   - If `batch_cycle && batch_mtp && use_mtp`: for every continuing slot, `draft_launch` before `commit_slot_prefixes`, then commit, then `draft_collect` in slot order.
   - Else: the existing path, untouched.
   - Cancellation: a slot cancelled after its launch is `draft_collect`ed and its proposals dropped, exactly as their patch does; every begun launch must be collected on every failure path before returning.
   - mrope table: set before the launch and again before the collect (a chain step can capture).

4. **Switch**: `STRATA_BATCH_CYCLE=1`, read once (static, like `STRATA_ROPE_TABLE`), default off, ignored when MTP is off. Log one startup line saying which mode is active.

## Exactness invariants to re-derive for SYCL (not copied)

- **Committed tokens cannot move.** A draft is committed only when it equals the target's own pick; drafts never feed the commit in this engine. State this in the commit message and test it.
- **Copy ordering.** On CUDA the argument is stream order. Here it is the drafter's queue: the row copy and the round must be submitted to the *same* queue in that order, and the main queue must not touch those rows until the next window.
- **Queue independence.** Each `MtpDrafter` owns `cs_`; confirm none of the round kernels spin on a flag or take a grid-wide barrier shared with the main queue (their patch singles out the QSA top-k barrier). If ours does, the overlap is unsafe and the patch stops there.
- **mrope table is host-side state.** Set it before both halves, as their adapter does.
- **The collect wait is ours to fix, not theirs to copy.** Our current `draft()` polls `h_out_` with a spin bound that gives up when the drafter's queue reports empty (`src/core/mtp.cpp:1722–1733`), with a comment recording that the DPCT port of the error check was always 0 and the wait therefore "gave up after 1024 spins and read a draft the GPU had not written". The split must make `draft_collect` wait on the `sycl::event` returned by its own round submit (or on that drafter's own queue state, never the main queue's), and the spin bound must be retired rather than carried across. Treat this as part of the work, not a detail: overlapping adds exactly the conditions the spin was papering over.

## Tests and gates

1. **Harness first (the real cost).** There is no batch-step test in our tree. Build one in the spirit of their `flash_batch_test`: a two-phase mock drafter built from each scenario's one-phase draft, driving the step function, asserting
   - the transcripts are equal with the switch on and off,
   - every `draft_begin` is ended exactly once,
   - the edge cases: cancel during the commit, failed launch, failed collect, failed commit.
   This harness is reusable for every future batch change, which is most of the value.
2. **Unit**: `draft()` == `draft_launch()` + `draft_collect()` on a fixture.
3. **Two-conversation live probe** (not TEB): two interleaved conversations, temperature 0, c=2, fixed seeds; run with the switch off and on; require identical tokens, identical `keep` decisions, and a reduced `gap` in `/metrics`.
4. **Sanity**: one TEB pass with the switch on must land inside the 187–195 band; c=1 must show no throughput change.
5. **Perf**: benchy at c=2 (`pp2048 tg128 @ d8192`, `--runs 3`), off vs on. c=1 is expected to be flat; if c=1 moves, something is wrong.

## Effort and risk

- Harness 1 d, drafter split 0.5 d, commit/reorder 1 d, validation 0.5 d → **~3 days**, riskiest part first (the harness).
- Risks: SYCL queue semantics being in-order by default (`dpct::queue_ptr` here — verify before relying on submission order); graph capture with two queues active; pinned-block lifetime; and the honest one: **no measurable win until we run concurrent conversations.**
- Open question to settle before coding: does any round kernel in our MTP path use a device-wide barrier or a spin flag? That single check decides whether the overlap is legal here.

---

# Item B: #67 MARKER_HOLD

## What their patch fixes

Their server has `literal_markers` (on by default): when a reply *quotes* `<|im_end|>` (inside a code fence, after an opening quote, mid-tool-call), the server emits the marker's text and continues the reply instead of ending it, up to `kMarkerNames = 64` per reply. The fence test counts lines starting with three backticks, so an unclosed fence looks like a quote at the reply's real end; the model then redraws the stop token our-patch-style, and the reply ends with the marker text 64 times.

`LAMINA_MARKER_HOLD=1` holds the marker's text until the next token: a stop token right after it ends the turn at the marker with the text withdrawn (`marker_withdrawals` in `/metrics`); any other token flushes the held text first through the same parser and stop-string cut, byte-identically. Off, no new path runs.

## Why this is not our bug

- Our engine has **no** `literal_markers`. Stop handling is `--eos-ids`, default `{248044, 248046}` (`src/program/generate.cpp:710`), and a stop token ends the slot (`generate.cpp:10027`, :10049, :10147). There is no "name the marker and continue" path, therefore no loop for the hold to break.
- Evidence: **0** occurrences of `<|im_end|>` or `<|endoftext|>` in the reply text of 14 TEB artifacts under `/data/models/strata/audits/xestrata-head-20261201/`.

## What would change the answer

1. We adopt literal markers (to stop truncating replies that legitimately quote a stop token). Then #67 comes with it, because the loop is a property of that feature, not of the engine.
2. We observe the loop: a reply ending in the same marker text many times. Grep gate to run before any work:
   `grep -c '<|im_end|>' <engine log>` plus a scan of reply text in the audit artifacts. Today both are zero.

## If we do take it

The equivalent change is in the serving layer, not the engine: the held-text queue lives where replies are detokenized and parsed (our Python serve wraps the engine's stream; their equivalent is `src/server/service_run.cpp`). Requirements, in order: a `marker_withdrawals` counter in `/metrics`; byte-identical streams whenever the next token is not a stop; a stop string whose last character occurs in the marker text disables the hold; every exit path (cancel, error, end of pass) flushes held text before terminating; and the "next turn" rule — the withdrawn tokens are in the slot but not in the client's history, so the slot must restore its turn checkpoint rather than resume.

Effort if it becomes applicable: ~1 day plus tests, most of it in the mock-engine test style their `test_marker_hold.py` uses.

---

## Sequencing

1. Settle the barrier/spin question (30 minutes, decides #48's feasibility).
2. Build the batch-step harness; land it with no behaviour change.
3. Port the drafter split; assert `draft == launch + collect`.
4. Land the reorder behind `STRATA_BATCH_CYCLE`, default off.
5. Validate: two-conversation probe, TEB sanity pass, benchy c2 off/on.
6. Only then consider turning it on for prod, and only if we expect concurrent traffic.
7. #67 stays parked until the gate in Item B changes.
