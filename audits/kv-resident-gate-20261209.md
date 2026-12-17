# GATE-INTEL on our B70: does `--kv-resident` change the answer?

Date: 2026-12-09. Host: B70 (Intel Arc Pro, 32656 MiB), image `localhost/strata-sycl:0217-hcq8-20261126`,
model Qwen3.8-Flash-Next GSQ-RCO-IQ3_S, `--kv int8`, `--max-context 262144`.

Motivation: upstream commit `48db640` (Niko1221/Strata, 2026-12-08) makes setup write no `--kv-resident`
on SYCL. Its gate: on a B70, UD-Q4_K_XL, engine 0.1.78, 128K, `--kv-resident 32768` -- the answer differs
from the first token against a 20K reference (0/64 greedy tokens agree) and decode is 15% slower
(137 against 161 tok/s); the same 128K start without the flag is 64/64.

Our production start carries `--kv-resident 32768` at 262144 and real agent traffic streams hard:
the engine log records a request with `94.95% of 49222128 block reads hit VRAM, 10005.0 MiB read from RAM`.

## Method

One prompt family, three arms, greedy decode (`temperature 0, top_p 1, enable_thinking false`),
only the KV residency window differs. Each arm is a full container restart of the production config
with one key changed; nothing else moves (`--batch 2`, `--spec 4`, `--batch-mtp`, `--prefill 8192`,
`--vram-reserve-mib 2300`, `--resident-experts`, `--pcie-frac 0.45`, `--indexer-top-k 2048`).

| arm | change | expert cache at load |
| --- | --- | --- |
| A | none (`--kv-resident 32768`, production) | 10658 slots |
| B | `--kv-resident 65536` | 10045 slots |
| C | no `--kv-resident` (whole 262144-cell K/V in VRAM) | 5951 slots |

Three probes per arm, at three context lengths (19607 / 64255 / 172111 tokens):

1. `needle` -- a unique fact ("BERYL-7742, 14 March 2031") at the very top of a 20K-170K memo, question at
   the end. With a 32768-cell window the needle is streamed out, so answering it means the RAM read worked.
2. `primes` -- "the 40 smallest primes, one line" (170 generated tokens).
3. `table7` -- "the 7 times table to 7 x 20" (196 generated tokens).

Probe scripts: `kvres_probe.py`, `kvres_long.py` in the milo scratch dir; results in
`kvres/result-<arm>.json`, `kvres/long-<arm>.json`.

## Result: every answer is byte-identical in all three arms

13 requests, three arms, three contexts: `needle` answers `codename=BERYL-7742 date=14 March 2031`;
`primes` and `table7` produce sha1 `f485363eb861` and `4be14f0d851e` in every arm at every context.
Repeats on arm A were also identical. No divergence at the first token, or at any token.

So the GATE-INTEL correctness failure does **not** reproduce on our engine build, our quant (IQ3_S
against UD-Q4_K_XL) or our context sizes up to 172K.

## Speed: no 15% penalty; the streaming arm was the fastest

Prefill / decode tok/s, same prompt, fresh-prefill requests:

| ctx | probe | A (32768) | B (65536) | C (none) |
| --- | --- | --- | --- | --- |
| 64K | primes | 1813 / 99 | 1388 / 95 | 1307 / 89 |
| 64K | table7 | 1823 / 101 | 1404 / 101 | 1322 / 93 |
| 170K | primes | 1413 / 98 | 1048 / 99 | 995 / 90 |
| 170K | table7 | 1505 / 100 | 1154 / 101 | 1089 / 91 |

Caveat, stated rather than smoothed: the arms differ in expert-cache size (A 10658, B 10045, C 5951),
so the delta is not the streaming kernel alone. What the numbers do settle is the sign: the only arm
that streams at 64K (A) is the fastest, and no arm shows the gate's 15% loss. Some prefill figures were
partly served from the parked-conversation cache (`prompt_n` 8213 of 172111 on the repeats); the first
pass in each arm was a full fresh prefill and agrees.

## The real cost of the flag is VRAM, and it points the other way

At a fixed `--max-context 262144`, dropping `--kv-resident` allocates the whole 3.09 GiB K/V in VRAM and
takes the expert cache from 10658 slots to 5951 -- 44% fewer experts on the card, before any speed
argument. That is why the flag is in production.

## Verdict

- Upstream's commit is a setup-path decision for the Qwen4 family on Intel. It does not disable KV
  streaming in the SYCL engine, and the flag still works there.
- It does not apply to us: `terminal/strata_control/qwen4_family.py` does not exist on our branch
  (1828 ahead / 6256 behind origin/main), and we launch from hand-written configs through
  `podman-strata.sh`, so setup never writes our args.
- On our start it changes nothing measurable in the answer and costs VRAM if removed. Keep
  `--kv-resident 32768`.
- Their 0/64 result is worth taking back to them as a report, not as a change to make here: it needs a
  reproduction on our engine build before it means anything for the SYCL port, and our 170K probes say
  the streamed read is intact on 0.1.63-era code.
