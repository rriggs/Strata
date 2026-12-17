# Strata upstream inventory: SYCL and our models since local HEAD

Snapshot: 2026-12-16 17:02 PST
Local: `34bc97095` (`sycl-spill-writer`, v0.2.17-40, engine 0.1.63)
Upstream: `origin/main` = `4f07a6b18` (v0.2.33, engine/Control 0.1.83)
Range: 2,408 commits, 16 release tags (`v0.2.18` through `v0.2.33`)
`engine/sycl`: 53 non-merge commits, 147 files, +20,675 / -4,155 lines

Scope: upstream `origin/main` vs local HEAD, filtered to SYCL and the two model
families we care about: Qwen3.8-Flash-Next (current B70 prod) and
Qwen4-35B-A3B (emerald, `http://10.100.0.3:8080/v1`).

---

## 1. PR #3800 vs PR #9244

**#9244 does not supersede #3800 for our SYCL build.**

| | PR #3800 | PR #9244 |
|---|---|---|
| State | OPEN (closed 2026-12-08, reopened 2026-12-12) | OPEN |
| Head | `52979c312` (2026-12-13) | `9e9f209b` (2026-12-10) |
| Base merge-base | `7db50583` | `7db50583` (486 commits behind current main) |
| Branch shape | Full `f-json-mask` branch with multiple `main` merges; latest validation at `dddfb4ae4`; parser fix `52979c312` | One commit, rebased onto v0.2.29-era main |
| SYCL token mask | Yes: `engine/sycl/src/program/generate.cpp` advertises `token_mask=2`, `engine/sycl/src/core/verify.cpp` has `apply_token_mask`, `test_tmask_apply` harness, B70 validation in PR body | **No.** No `engine/sycl/...` token-mask implementation and no SYCL `token_mask=2` advertisement |
| Body limit | SYCL listed with hardware validation | Explicitly: "Native token masking is active on CUDA/HIP builds only (Metal and SYCL do not advertise `token_mask=2` in this PR and continue using `prompt_and_validate`)" |

Additional facts:
- #9244's body says #3800 was "closed for housekeeping" and calls `7db50583` "current main". Both are stale: #3800 was reopened on 2026-12-12, and `7db50583` is 486 commits behind `origin/main` today.
- #3800 still carries the SYCL mask exchange and the SYCL apply-kernel row-offset fix (`c8921a3d`, then `f1a8e86a`); its PR body records a B70 (Arc, AOT `bmg-g31`, engine 0.1.59.1, Qwen3.8-Flash-Next IQ3_S, `--spec 4 --mtp`) run with 0/6 and 0/5 masked corruption after the fix, full draft depth, no token-mask fallback.
- Current `origin/main` has **no** token-mask code at all. `terminal/serve/constrain.py` and `engine/include/strata/core/token_mask.hpp` exist only on our local carry and on the PR branches. Any rebase onto v0.2.33 without #3800 loses constrained decoding and `llguidance` integration.

Disposition: keep carrying #3800 (or port its SYCL half onto #9244 if upstream takes #9244). If #9244 lands alone, our SYCL B70 path regresses to `prompt_and_validate` for JSON schemas.

Evidence:
- PR #3800: https://github.com/Niko1221/Strata/pull/3800
- PR #9244: https://github.com/Niko1221/Strata/pull/9244

---

## 2. SYCL changes since local HEAD

Raw list: `git log --oneline --no-merges HEAD..origin/main -- engine/sycl`

### A. Qwen4-35B-A3B support and Intel main route

- `89561aaaf16b3fc9f29d998e01a1172e8dcaab12` — qwen4exp: support Qwen4-35B-A3B in the engine and packer. New shape: 40 trunk layers (+ in-file MTP block), hidden 2048, 16:2 query/KV heads, 30 GDN + 10 QSA layers, 256 experts top-8, ff 512, HC low-rank 256, 1M native context; `qwen4` tokenizer pre-rule; q4_lite geometry reads `nextn_predict_layers=1`; QSA per-KV-head ratio `G` derived from compiled geometry.
- `c147819ba8fa0acfad35ee565cab1a88d5717143` — Qwen4 MTP sidecar converter (`tools/mtp_qwen4_rt.py`) with no engine change. Published sidecar measured +15%/+27% (2x V100) and +6%/+27% (1x V100) chat/agent decode at 40.3% acceptance (`--spec 4`).
- `61c21fece271d36224c0bb5a2d36187ae9e94af9` — CUDA DFlash2 for Qwen4-35B-A3B, causal block attention, prefill block-input taps. SYCL equivalent: `708f480a19307a44d21264bc499818a02acbc3ae` adds Qwen4 DFlash2 plus GSQ-RCO/UD expert codecs, in-place Q8_0 SoA cache, Q5_1/IQ4_XS ESIMD MoE to `engine/sycl`.
- `b8540baea3b67ed5a7f2f246e69a3a56506808e5` — SYCL port of Q4S per-expert layout, source, cache, grouped/XMX kernels, and `MTP.strata`; `5747f574f` restricts Q4S sources to q4_lite builds.
- `f51c0b4f48318d3ce9e545cde14cf4e4b8ee7176` — SYCL q4_lite port: `--serve`, STRP 8 GB partial-VRAM + USM host slabs, in-place S8 trunk, 64K MTP, Qwen4 DFlash2.
- `a6c5acac0769981bd2e84f9377a870fd2cfef05d` / `ec97dba777564463ffa404f2b55309a9f6e09afd` / `76839b089b391241812d8d0932232c3f0791f5a2` — 0.2.32 "one engine" decision: on NVIDIA, Intel Arc and Metal every Qwen4-35B-A3B tier runs on main `strata`; SYCL and CUDA packages no longer carry `strata-q4-lite`. On Intel the `.strata` tiers use the package's CPU `strata-vision` (capability word `strata_vision`); older 0.1.79/0.1.80 packages have no reader, so pictures are off until updated. Loop is not available on Intel.
- `3bb88a5aee21c91a6e18bbef0f0296557da1ac76` — Control enables Intel SYCL Qwen4 tiers, Dec-7 GSQ-RCO quants, DFlash2, STRP profile, DXGI telemetry, ReBAR check.
- `e3e624859` — Intel review fixes: Auto drafter rule for Intel, GSQ-RCO-Q2_K_XL Intel-only, direct Level Zero copy fallback, runtime BMG G31/G21 check, `STRATA_SYCL_DENSE_Q8=0` rollback.

### B. Battlemage / B70 performance

- `1109ad7b3eeb3f79d67d781fe7d6b47327407195` — ESIMD dense GEMM on by default on Battlemage. Measured on Arc Pro B70 (bf16 in / fp32 out, 4096 tokens): 64-72 TFLOP/s vs 29-31 packed-B SLM and 22-25 large-GRF; max relative error <1e-5. `STRATA_DENSE_GEMM_ESIMD=0` turns it off.
- `1fdb22f896232575e8fe3a7e6be22c2b5861a903` — kquants Q2_K / Q3_K / Q2_0 expert layers on the grouped XMX prompt GEMM (Battlemage). GSQ-RCO-Q3_K_XXS 4K prefill measured 912 tok/s before vs Q4_K_S 2,177; scope is Q2_K/Q3_K matrices and Q2_0 gate/up outside the 2560-wide Flash-Next shape.
- `d78572329d6ea91a7f6d70afacae0477d84c40db` — `kq_group` default only for builds without oneMKL. **Linux oneMKL builds default off** unless `STRATA_PF_KQ_GROUP=1`; Windows AOT (`STRATA_SYCL_NO_ONEMKL`) defaults on. Only the Windows no-oneMKL route was measured bitwise-equal on B70.
- `270ffeeef6baafc17fa195ebf78cd40d37380575` — unlock Battlemage fast paths and native MTP for q4_lite.
- `4511c077caeec8266a4dd49f2fb3be23500e1cee` — Battlemage q4_lite prefill/decode/MTP XMX optimizations, zero host spill; 256 MiB dense slabs on Battlemage; token_embd in VRAM.
- `d3bcc55677cf4abc8c83b5b8fb79b4b4096ec145` — trunk Q8_0 XMX SoA slab, ESIMD `load_2d` GR (LR=256), Level Zero v2 auto-init on Windows.
- `c5b43d08a5f0ad0f8df0cfd06807b9c1d400aecf` — dynamic Level Zero VMM/DMA ABI, DXGI budget, 128 MiB USM slabs, dual SG16/SG8 XMX.
- `ef1b7cea979148afb6422ab0c520e2f4cbee09a3` — serve BF16/F16 dense projections as Q8_0 (#4741), planar Q6_K `--mtp-q4 all`, Q2_K mmvq, Windows parity flags. `STRATA_SYCL_DENSE_Q8=0` keeps file BF16/F16.
- `2258fe543607cbe52848e634d89198af3ac474f9` — Intel setup/server rule: `--spec 2` on a single Arc B-series card without a draft layer (measured B70 50.3 vs 46.0 vs 42.4 tok/s for spec 2/3/4); opt-in `--vram-reserve-floor-mib`.

### C. Correctness and stability

- `cee6c552da5f3b47e53e751a10cd6486cab03c52` — fix `--kv-resident` tail freeze (remove cooperative `root_sync` in `kv_stream`/`kv_q4`, dedicated `kv_copy` queue) and `--kv k8v4` XMX/nibble shift (#7105, #6673).
- `80660181eee73a5f4dec133077746426f13578c8` — `native_expert_parity` `ggml_cpu_init`, `gdn_q8_1_store` fp16 clamp, `row_top_prob_split` fence.
- `41ecc8eafcd924ae690ad00fea574eb660b26073` — SYCL `qsa_state_bytes` / `qsa_state_init` take the parameters added in #9141 to `layer.hpp`.
- `a14852288d0ea575f6caea47fb71f2845ee0425c` — SYCL/Metal definitions follow shared-header new signatures after the R9700 merge (dflash2 conv, kernels, `Gemm::native`, etc.).
- `7b92161d267cbe47bf5dcce83eef6c9b61405ddc` — fix `=0` env-flag polarity conflicts across 7 switches.
- `02c02d3c22f825a4d9e8d9cbf991c51056d7a322` — derive QSA prompt-attention GQA ratio G from `kCompiledGeometry` (#2808).
- `c7ae8583c` — opt-in MMVQ KREG, bitwise IQ table decode, QSA batch verify, fused HC reads (#2804, #2802, #2806, #2812).
- `71e109b84` — opt-in FP32 TLA prompt attention, XMX QSA block scorer, 8-query union prompt attention (#6366, #6045, #6364, #3941, #2808).
- Q4S parity fixes: `5f7398a42`, `bf001a5b4`, `87fe0e1c4`; SYCL compile fixes: `62261f0d1`, `474d7dc54`, `ab71b1e49`.

### D. Multi-GPU / batching (opt-in)

- `97d1aa08e3d0bf18fbcdc045c85ae12b4011fdac` — opt-in 2-GPU `--expert-parallel-device` for decode and prefill (#3273, #5724).
- `983b9d7a20078808ee942bc4c52fbb67c66563af` — opt-in `STRATA_PW_WITH_BATCH` and `--batch-mtp` on 2-GPU layer split (#5811, #5815).
- `c73dfd424` — 2-GPU `--pipeline-windows 2`, host expert bounds checks, Windows spin bound.
- `2f48dc4c5` — opt-in ESIMD IQ2_XXS prompt experts, aux-CPU stager pinning, mirror drop-cache/stats.
- `983b9d7a2` / `2258fe543` also affect two-card Intel setup rules.

### E. Setup, packaging, telemetry

- `3c17965b4a02293ffda39baa892d6288026bb1e2` — fix `setup_intel.py` for the 0.2.16 layout paths, venv handoff, and `strata-sycl.sh` env/runner (#7631, #7109, #6296, #4201, #7234, #3248). Relevant before rebasing our container recipe.
- `2da6177dd` — per-card BAR0..5 VRAM, drm-pdev fdinfo filtering, xe pkg sensor lookup in `gpustat` / `xe_telemetry`; upstream **removed** `99-intel-pmt-telemetry.rules` and `intel-pmt-perms.sh` from the tree.
- Intel packages: 0.2.32 ships engines 0.1.81; Qwen4 `.strata` kquants require engine >= 0.1.80 (`314779ad0`); current main is 0.1.83. SYCL/CUDA/Metal packages no longer contain `strata-q4-lite` (0.2.32 onward).
- Windows-only work (large share of the 53 commits): Windows Qwen engine build, Windows UMA sizing, UR memcpy bypass, Windows parity flags, DXGI paths. Not B70 Linux impact except shared files/fixes above.

---

## 3. Shared engine / model changes that affect Qwen3.8-Flash-Next or Qwen4-35B-A3B

### Qwen3.8-Flash-Next

- **Looped adapter (`Looped Qwen3.8-Flash-Next`)**: `0703867d1` / `1b0e6a2ba`; compiled only into q4_lite builds (`STRATA_WITH_LOOP`). Opt-in, not on the main default build.
- **QSA prompt/decode/attention work**: geometry-derived ratios (`89561aaaf`, `02c02d3c2`), batched KV append (`744b5d74b`), opt-in FP32 TLA prompt attention / XMX block scorer / 8-query union (`71e109b84`), batch verify (`c7ae8583c`), QSA state signature change (`41ecc8eaf`).
- **Speculative decoding**: suffix drafter v5 and PackBpeCodec/lazy JSON/diff shadow suffix automaton proposers (`50351fc75`, `766c6819d`); UBTree + 0-ULP BV=8 DFS GDN tree verification, opt-in `STRATA_UBTREE` (`9a9823470`); MTP updates in `engine/src/core/mtp.cpp`, DFlash2 rework (`61c21fece`, `7d447c688`, `5c54188b9`, etc.).
- **KV/memory**: low-VRAM Elastic VMM KV + borrow/return, Slim Slots, shared paged KV pool (`b7d5d232c`); CUDA Green Contexts / busy-aware prefill (`4c1d6242c`); commit graph batching (`6f3e38100`). These are shared changes; verify SYCL coverage before assuming B70 gets them.
- **Serving defaults**: `STRATA_TINY_CACHE=1` / `STRATA_ADAPT_MID` tuning documented in `docs/DETAILS.md`; Qwen4/Loop and other model-default changes; `STRATA_PREFILL_CPU_SHARE` / route-tail documentation updates.
- **Token mask is absent from main**: local #3800 carry is the only constrained-decoding path in our build.

### Qwen4-35B-A3B

- New `qwen4exp` family and q4_lite shape (`89561aaaf`).
- Main-engine route on CUDA/SYCL/Metal since 0.2.32 (`a6c5acac0`, `ec97dba77`, `76839b089`); on Intel SYCL: main `strata`, CPU `strata-vision` only, no Loop, `.strata` Compact/Balanced/Ultra supported (B-series only) plus UD/GSQ-RCO GGUF builds.
- SYCL-specific Qwen4 support: GSQ-RCO/UD codecs, in-place Q8_0 SoA cache, Q5_1/IQ4_XS ESIMD MoE, Qwen4 DFlash2 (`708f480a1`); Q4S per-expert layout/source/cache and grouped/XMX kernels plus `MTP.strata` (`b8540baea`).
- DFlash2 for Qwen4: CUDA support `61c21fece`, SYCL support `708f480a1`, auto block-input tap `5c54188b9`, batch-invariant rebuild and stream fixes `7d447c688`, layer-split tap flush `fbeac818b`.
- MTP: standalone sidecar converter `mtp_qwen4_rt.py` (`c147819ba`), explicit `--mtp-sidecar` / `STRATA_QWEN4_MTP_SIDECAR` support, Unsloth 252c8a4e pins; default `--spec` guidance in `docs/QWEN4_35B.md`.
- Docs: `docs/QWEN4_35B.md` now documents the one-engine end state, MTP sidecar, DFlash2, KV formats, multi-GPU/parallel measurements. `docs/INTEL.md` documents the SYCL Qwen4 main route and CPU vision.
- `docs/AI_REFERENCE.md` still lists only Qwen3.8 and Qwen3.6 top-level families at v0.2.33; Qwen4 is documented separately in `docs/QWEN4_35B.md` and `docs/MODELS.md` does not list it in the quick-start families. Do not treat AI_REFERENCE as complete for Qwen4.

---

## 4. Local-carry compatibility notes for rebasing onto v0.2.33

- `ConversationSpill` and `message_checkpoint_boundary` SYCL code are present upstream; our local SSD-tier / checkpoint carries should be diffed against upstream before reapplying.
- `STRATA_HC_Q8` exists upstream, but upstream **keeps the BF16 copies in the arena**; our local `34bc97095` removes them and adds an `HcScratch` per-(device,class,slot) path. Expect a real conflict in `engine/sycl/src/core/native_dense.cpp`.
- `--indexer-top-k` (`ebdf038cb`) is **not** upstream; keep local if needed.
- PCIe host permission work (`08cc0a979`, `99-intel-pmt-telemetry.rules` / `intel-pmt-perms.sh`) is not in upstream; upstream deleted those files.
- Local container recipe (`152abf41d`) and `llguidance`/`numpy` addition (`0bcc60ea0`) are local only and must be retargeted at 0.2.33 paths.
- #3800 mask code (`a47922338`, `51aaaa2fd`, plus `engine/sycl/src/core/verify.cpp`, `engine/sycl/src/program/generate.cpp`, `terminal/serve/constrain.py`, `test_tmask_apply`) is not on main; #9244 drops the SYCL half.
- Working tree has uncommitted edits to `engine/sycl/CMakeLists.txt`, rope kernels (`rope.hpp`, `rope_scaling.hpp`, `rope.dp.cpp`) and several untracked files; stash/branch them before any rebase.

---

## 5. Recommended next steps

1. Decide whether SYCL B70 moves to v0.2.33 or stays on 0.2.17 until #3800 lands. #9244 alone is not a replacement.
2. If moving to v0.2.33: branch a fresh port, cherry-pick local commits one by one, resolving the `STRATA_HC_Q8`/`native_dense.cpp` conflict deliberately and re-adding the #3800 SYCL mask half (or porting it onto #9244).
3. Re-run B70 benchmarks against the new engine, watching:
   - ESIMD dense GEMM default (measured 64-72 TFLOP/s vs 29-31) on prompt path.
   - `STRATA_PF_KQ_GROUP` default off on Linux oneMKL builds; test `=1` for GSQ-RCO kquants.
   - `--spec 2` default rule on single B-series without draft layer; keep explicit `--spec 4 --mtp` where our prod config wants it.
   - `--kv-resident` / `k8v4` fixes, QSA state signature changes.
4. For Qwen4-35B-A3B on emerald/SYCL: confirm the engine version and whether it is the 0.1.81+ main-route build; `.strata` tiers need engine >= 0.1.80 and a package with `strata` main-route capability (`strata_vision` for CPU pictures).
