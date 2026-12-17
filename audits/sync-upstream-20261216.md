# Plan: sync our SYCL B70 build to upstream v0.2.33

Date: 2026-12-16
Source branch: `sycl-rope-table` = `4cc6bbbc0` (v0.2.17 + local carries + rope split + audit notes)
Target: `origin/main` = `4f07a6b18` (v0.2.33, engine/Control 0.1.83)
Delta: 2,408 commits; 53 non-merge SYCL commits; 147 SYCL files (+20,675/-4,155)
Inventory: `audits/strata-upstream-inventory-20261216.md`

Status: proposed; no execution until approved. No push without separate approval.

## 0. Decisions to settle before branching

- **Token mask carrier.** Use PR #3800 head (`52979c312`) as the mask source, not
  the local 0.2.17 port. #3800 is open, was reopened 2026-12-12, carries the full
  SYCL `token_mask=2` path and the row-offset fix. #9244 is open but one commit on
  a stale base (486 commits behind current main) and has no SYCL mask
  implementation; its own limits say CUDA/HIP only. If upstream lands #9244,
  port #3800's SYCL half onto it first.
- **`STRATA_HC_Q8` local skip (`34bc97095`) — DROP.** Upstream has its own
  `STRATA_HC_Q8`; use upstream behavior only. Do not port the local no-BF16-copy
  path or its `STRATA_HC_NO_SKIP` switch.
- **`--indexer-top-k` (`ebdf038cb`) — DROP.** Remove the flag and drop
  `--indexer-top-k 2048` from the production config; use the GGUF geometry
  default (2048).
- **Container llguidance — KEEP if #3800 stays.** Main's default install no
  longer pins llguidance. Retarget `0bcc60ea0` (`llguidance==1.9.1` + `numpy`)
  onto the 0.2.33 container.
- **PCIe PMT permission (`08cc0a979`) — KEEP.** This is host-install tooling, not
  engine code: a udev rule (`/etc/udev/rules.d/99-intel-pmt-telemetry.rules`) and
  helper (`/usr/local/sbin/intel-pmt-perms.sh`) that chgrp the Intel PMT sysfs
  node to group `render`, plus the `docs/INTEL.md` paragraph. Re-apply it cleanly
  on 0.2.33; the container must carry the group (`--group-add=keep-groups` with
  rootless podman, `--group-add $(getent group render | cut -d: -f3)` with
  docker).

## 1. Stage 0: freeze live production and baseline

1. Record live container image ID/tag, launch command, effective config, mounts,
   engine version, health/status, slots, and memory headroom; redact credentials.
2. Tag the exact live image with a distinct rollback tag (do not move existing
   tags).
3. Save the live effective config, launcher, and container recipe under
   `/data/models/strata/audits/sync-0233-20261216/`.
4. Capture baseline with our existing probes:
   - health + `/v1/status` (`constrained_decoding`, engine version)
   - text/tool call + `response_format` schema (mask)
   - MTP acceptance / decode tok/s on a fixed prompt
   - vision request (CPU reader)
   - two interleaved conversations for prefix reuse
   - conversation SSD spill A/B or at least spill log lines
5. Gate: rollback artifact recoverable, baseline documented.

## 2. Stage 1: build the sync tree without touching production

Recommended topology:

1. Create `sync/0233-sycl` from `origin/main` (`4f07a6b18`).
2. Create a mask-carry branch from `pr/3800` (`52979c312`), merge
   `origin/main` into it (486 commits), resolve conflicts in
   `engine/src/program/generate.cpp` and `terminal/serve/server.py`; run the
   mock serve suites. If this merge is accepted, it becomes the base for the
   SYCL sync.
3. On top, apply local deltas in this order (small, reviewable commits):
   - `62405d145` rope table split + test (already clean; cherry-pick).
   - `2cfb15ce2` SYCL SSD `BackgroundWriter` integration. Upstream 0.2.33 has
     the SYCL `ConversationSpill` but still writes on the serve thread (see
     comment in `engine/sycl/src/program/generate.cpp`); re-derive the writer
     wiring against current call sites.
   - `a4bd1cfc5` spill read limits: verify whether upstream already carries the
     same draft-layer limit fix; keep only if still missing.
   - `0bcc60ea0` container llguidance/numpy plus the container recipe delta
     retargeted to the 0.2.33 container.
   - `08cc0a979` PCIe PMT host rule/helper and the `docs/INTEL.md` paragraph,
     retargeted to the 0.2.33 docs layout. No engine code.
   - `4cc6bbbc0` audit notes and `.gitignore` entries.
4. Drop as upstreamed, obsolete, or superseded:
   - `f194b3582` SYCL ConversationSpill (upstream now has it).
   - `d0540ad76` checkpoint carry (upstreamed).
   - `a47922338` old #3800 port and its old merge-resolution commits
     (`51aaaa2fd`, `38c612b40`, `80c92284c`, etc.); replaced by #3800 head.
   - `34bc97095` local `STRATA_HC_Q8` no-BF16-copy path (decision: use upstream
     `STRATA_HC_Q8` only).
   - `ebdf038cb` `--indexer-top-k` (decision: drop; remove
     `--indexer-top-k 2048` from the production config).
   - `152abf41d` 0.2.17 container retarget; `3142b66b9`, `cc06e2d26`,
     `b4a305a1a` old layout/CI/Docker fixes superseded by 0.2.33.
5. Gate: diff against `origin/main` contains only our intended SYCL/model carry;
   every dropped commit has a disposition note in the sync audit file.

## 3. Stage 2: CPU/build gates and candidate image

1. Reconcile the container with upstream 0.2.33 layout and our packaging needs:
   - AOT `bmg-g31`, oneAPI 2026.1.1, Intel-owned sources only.
   - Keep `llguidance==1.9.1` + `numpy` in runtime if #3800 stays.
2. Build in a throwaway build stage; produce a uniquely tagged candidate image
   `localhost/strata-sycl:0233-sync-20261216`, leaving prod and rollback tags
   intact.
3. Run CPU-only gates from the candidate tree:
   - `rope_table_test` (expect 0 failures)
   - `conversation_spill_test`
   - `test_tmask_apply.sh` / any #3800 SYCL mask harness
   - `ctest -R '_parity$'` where fixtures exist; record skips/failures
   - `terminal/serve` `test_constrain`, `test_structured` with and without
     llguidance
   - `terminal/tools` Intel/Qwen4 setup tests; `test_setup_sycl` / two-card spec
     tests
   - `--version`, linked libraries, and manifest/package checks.
4. Gate: build exits 0, no new failures against the same-day baseline, candidate
   image tagged and smoke-started without a GPU if supported.

## 4. Stage 3: exclusive GPU correctness window

1. Inspect slots and stop production by exact container identity; announce the
   window. Never run two engines against the same card.
2. Start candidate with the production Qwen3.8-Flash-Next IQ3_S config, with
   `--indexer-top-k 2048` removed (default is 2048). Verify:
   - health, `/v1/models`, `/v1/status`: engine 0.1.83+, context 262144,
     `constrained_decoding: true` if mask is carried.
   - MTP/drafting loads and accepts drafts; `--kv-resident` behavior.
   - vision request uses CPU reader and returns coherent text.
   - schema-masked JSON request is valid first pass; tools + `response_format`
     works.
   - two concurrent conversations reuse prefixes; SSD spill writer works and
     restores correctly.
   - parity/smoke tests that need GPU: selected SYCL parity targets, rope
     positions at 262144, attention/QSA checks.
3. Optional Qwen4-35B-A3B smoke on B70: confirm the main-route SYCL path loads a
   converted tier/GGUF and serves one request; note CPU vision and no Loop.
4. Gate: no crash, GPU fault, corrupted masked turn, malformed tool call, or
   cache/prefix regression. On failure restore rollback image and stop.

## 5. Stage 4: performance and default-change gates

Measure old prod image vs candidate on the same config, interleaved arms, fresh
server where needed:

- Decode/prefill tok/s on fixed prompts; MTP acceptance.
- Prompt path with ESIMD dense GEMM default on Battlemage; record whether
  `STRATA_DENSE_GEMM_ESIMD=0` changes anything.
- `STRATA_SYCL_DENSE_Q8=0` if dense conversion affects quality/speed.
- `STRATA_PF_KQ_GROUP` default off on Linux oneMKL; test `=1` only if a Qwen4
  GSQ-RCO/K-quant path is exercised.
- Spill writer A/B (`STRATA_SPILL_SYNC=1` vs writer) on the new tree; verify the
  previous ~+500 ms paired improvement still holds.
- Verify PCIe traffic readings appear in `/metrics` with the PMT rule installed
  and `--group-add=keep-groups`; without them they stay empty.
- Setup default `--spec 2` on a single B-series card without draft layer: verify
  our production config keeps explicit `--spec`/`--mtp`.

Gate: no reproducible regression above noise/5% without explanation; any
regression has a documented cause and mitigation.

## 6. Stage 5: production switch and observation

1. Promote only the validated image; keep the rollback tag.
2. Recreate via `/data/models/scripts/podman-strata.sh` with the production
   config (never bare `podman restart`).
3. Verify exact image, live effective args, health, models/context, mask/tools,
   vision, MTP, prefix reuse, spill writer, and memory/expert-cache count.
4. Observe at least 30 minutes of real traffic; watch GPU faults, restarts, cache
   losses, engine stderr, and memory pressure. Report observation gaps honestly.
5. Rollback triggers: correctness/concurrency failure, GPU/runtime instability,
   memory exhaustion, or sustained unexplained regression.

## 7. Stage 6: cleanup and upstream follow-up

- Record final engine version, image ID, config deltas, test matrix, and
  benchmarks in `/data/models/strata/audits/sync-0233-20261216/`.
- Delete dead local branches only after Rob approves; do not prune rollback
  images until acceptance.
- Feed back B70 measurements to upstream: #3800 SYCL validation, Qwen4 SYCL
  main-route/vision behavior, and any regression found.
- Keep the PCIe PMT host rule/helper and `docs/INTEL.md` paragraph; verify the
  host install commands still match the 0.2.33 docs.
