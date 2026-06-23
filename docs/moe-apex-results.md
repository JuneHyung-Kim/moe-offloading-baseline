# MoE-APEX prototype — measurement results

## Phase 1: naive-streaming baseline (decode load vs. compute)

The starting question: on this engine, with experts offloaded and **no cache, single precision,
no prefetch**, how is per-token decode time split between *reading* experts and *computing* them?
That split is the headroom the three mechanisms have to work with.

### Setup

- Model: **Qwen3-30B-A3B, Q4_K_M** (18.56 GB GGUF; 48 layers, 128 experts/layer, top-8).
- Engine: CPU backend, 20 threads. Box: 20 cores, 30 GB RAM, NVMe.
- Non-expert weights resident in DRAM: **997.5 MB** (~5% of the model); all 128×48 experts stay in
  the file and are `pread` on demand. Per decode token the router selects 8 experts/layer, so each
  token reads **870.9 MB** of expert slices (8 × 48 × {gate,up,down}, Q4_K_M) — re-read every token
  because there is no cache.
- Workload: greedy decode, 15 decode steps, `--ctx 2048`. Single run per regime.
- The dev box's SSD cannot be made slower, so we **bracket** the regimes by toggling the OS page
  cache (this is *not* a simulated slow device — it only changes whether a read is served from DRAM
  or reaches the SSD):
  - **warm** — the file is in the page cache, so each `pread` is a DRAM copy. Upper bound: "experts
    fit in fast memory."
  - **cold** (`--cold-reads`) — each slice is dropped from the page cache after reading
    (`posix_fadvise DONTNEED`), so the next read misses and reaches the SSD. The offloaded case.
  - A real edge device with slower storage sits at or beyond the cold numbers.

### Results — absolute time per decode token (the honest view)

| regime | total ms/tok | expert read | expert compute | non-expert |
|--------|-------------:|------------:|---------------:|-----------:|
| warm (page cache → DRAM) | **226.9** | 162.0 ms | 38.1 ms | 25.2 ms |
| cold (page-cache miss → SSD) | **825.1** | **707.0 ms** | 76.0 ms | 39.6 ms |

The page-cache vs. SSD difference shows up exactly here, in absolute time:
- **Expert read: 162 ms → 707 ms (4.4× slower).** Effective bandwidth ~5.4 GB/s (DRAM copy) vs.
  ~1.2 GB/s (SSD), for the same 870.9 MB/tok.
- **Total token: 227 ms → 825 ms (3.6× slower).**

Share of total decode time (secondary — the % look similar only because compute/non-expert are both
small; the real story is the absolute ms above):

| regime | expert read | expert compute | non-expert |
|--------|------------:|---------------:|-----------:|
| warm | 71.9% | 16.9% | 11.2% |
| cold | 86.0% |  9.2% |  4.8% |

(read = `pread` + stage copy; compute = expert SwiGLU matmuls incl. Q4_K dequant; non-expert =
attention + router + LM head. The three buckets cover ~99% of decode time.)

### Figures

![Per-layer decode pipeline](images/phase1_pipeline.png)

Each layer runs non-expert → expert load → expert compute serially; per layer the load block
(~14.7 ms) is ~9× the compute block (~1.6 ms), so the timeline is almost entirely loading — the
"load on demand" baseline. Later phases can add "with cache" / "with prefetch" rows for a
before/after (cf. the paper's Figure 1).

![Decode time composition](images/phase1_decode_breakdown.png)

One decode token: expert read 707 ms (86%) ≫ expert compute 76 ms (9%) ≫ non-expert 40 ms (5%).

(Both figures: `python3 tools/plot_phase1.py`; pass `--json <run>.json` to render from a fresh run.)

### Reading

- **Decode is read-bound** in both regimes (read is the largest bucket: 162 ms warm, 707 ms cold).
  The cold share (86%) matches the paper's own breakdown (Fig. 19: 85.8% RTX 4090, 88.1% Jetson
  Orin). The premise the whole approach rests on holds on this box and model.
- **Even warm is read-bound (162 ms).** With no cache, every token re-reads its 870.9 MB of experts;
  even when that read is just a DRAM copy, the *volume* dominates. So a resident expert **cache**
  (Phase 2) has large headroom *even before* the SSD penalty — it removes the re-read for hot
  experts. The SSD penalty (162 → 707 ms) is additional headroom on top.
- **Mixed precision** (Phase 3) attacks the 870.9 MB/tok directly: a low-precision copy for
  low-importance experts cuts bytes ∝ bit-width, and since the read is bandwidth-bound, time scales
  with bytes — in both regimes.
- **Prefetch overlap is bounded**, as predicted: cold read (707 ms) ≫ expert compute (76 ms), so
  overlapping one layer's read behind its compute hides at most ~76 ms. Hiding the rest needs
  issuing reads several layers ahead — the multi-layer-ahead question for Phase 4.

### Caveats

- CPU compute (20 threads); a GPU would shrink the compute bucket and make reads an even larger
  share.
- The cold read reaches ~1.2 GB/s effective (this box's NVMe via `fadvise`, plus per-expert syscall
  and a stage copy) — it is the real device, not an artificially slowed one. A slower edge device
  (eMMC/UFS) would make reads even more dominant.
- Single run, 15 greedy decode steps; expert selection is data-dependent, so the warm run still
  pays first-touch reads. Numbers are indicative, not a tuned benchmark.

### Conclusion

The naive-streaming baseline is **read-bound** (read is 162 ms warm / 707 ms cold per token — the
largest cost in both), so the cache and mixed-precision mechanisms target the right thing. Next:
**Phase 2 — resident expert cache**, to turn the repeated 870.9 MB/tok re-reads into cache hits.

## Phase 1b: int8 (Q8_0) re-baseline — the committed high-precision tier

Phase 1 measured **Q4_K_M**. But Q4 is a *memory-forced* quant, not an accuracy anchor (it carries a
real ~1–3% perplexity loss). For the adaptive-precision work the **high** tier should be near-lossless.
We therefore commit to **int8 (Q8_0)** as the high-precision tier — which is exactly the paper's
**edge (Jetson Orin)** configuration: the authors likewise drop fp16 → int8 on edge "as the float16
versions are too large and slow to run due to the SSD's slow read speed." All cache (Phase 2) and
precision (Phase 3) numbers are measured against this int8 baseline.

### Setup
- Model: **Qwen3-30B-A3B Q8_0** (32.5 GB). Same workload: greedy, 15 decode steps, `--ctx 2048`.
- Added `--threads` to the CLI (defaults to detected core count). Box: 20 cores, 30 GB RAM, NVMe.
- Resident (non-expert) weights now **1597.4 MB** (vs 997.5 MB at Q4). Each token reads **1668.9 MB**
  of expert slices (vs 870.9 MB at Q4) — **1.9×**, tracking the bit-width ratio (Q8_0 ≈ 8.5 bpw vs
  Q4_K_M ≈ 4.5 bpw).

### Threading: batch-1 decode peaks at 8 threads, not 20
Decode is batch-1, so every matmul is a small gemv and each token issues ~96 graph submissions
(2 per layer × 48). Past ~8 threads, ggml's per-submission threadpool sync overhead outweighs the
parallelism and **everything** (load included, via memory-bandwidth contention) gets slower:

| threads | decode ms/tok | expert load | compute | non-expert |
|--------:|--------------:|------------:|--------:|-----------:|
| 4  | 383.7 | 260.5 | 78.7 | 42.2 |
| **8**  | **370.2** | 244.6 | 77.6 | 45.5 |
| 12 | 558.2 | 311.3 | 136.0 | 107.5 |
| 16 | 639.5 | 323.0 | 154.4 | 158.1 |
| 20 | 753.6 | 341.2 | 178.6 | 229.2 |

(Phase 1's 20-thread choice was therefore suboptimal for batch-1 decode.) The baseline below uses
**8 threads**.

### Results — absolute time per decode token (int8, 8 threads)

| regime | total ms/tok | expert read | expert compute | non-expert | read % |
|--------|-------------:|------------:|---------------:|-----------:|-------:|
| warm (this workload's experts cached) | **370** | 245 | 78 | 46 | 66% |
| cold (`--cold-reads` → SSD) | **~1650** | ~1480 | ~115 | ~50 | **~90%** |

(cold is the median of 3 runs, 1433–1664 ms/tok; read = `pread` + stage copy.) Effective read
bandwidth: **~6.8 GB/s** warm (DRAM copy) vs **~1.1–1.3 GB/s** cold (SSD — matching Phase 1's
~1.2 GB/s on the same box).

### Reading
- **int8 is even more read-bound than Q4**: cold read share **~90%** (vs Q4 cold 86%), because the
  same top-8 selection now moves 1.9× the bytes. The precision lever (Phase 3) attacks exactly this.
- **★ No clean warm upper bound.** The 32 GB int8 model **exceeds this box's 30 GB RAM**, so the page
  cache cannot hold it — "warm" only holds the experts a *given* workload touches, and `--cold-reads`
  poisons it for the next run. Unlike Q4 (18.5 GB, fully cacheable), **int8 genuinely does not fit in
  fast memory** → the offloaded (cold) regime is the real operating point, matching the
  memory-constrained edge premise more honestly than Q4 did.

### Figures

![int8 per-layer decode pipeline](images/phase1b_pipeline.png)

int8 per-layer decode pipeline (load on demand), cold reads. Each layer runs non-expert → load →
compute serially; the load block (~30.8 ms) is now **~13× compute** (~2.4 ms), even more load-dominated
than Q4 (~9×). Phase 2 can add a "with cache" row for the before/after.

![Q4_K_M vs int8 cold decode composition](images/phase1b_q4_vs_int8.png)

Cold (offloaded) decode composition, Q4_K_M vs int8 (Q8_0). int8 moves **1.9× the bytes** per token
(870.9 → 1668.9 MB) and is **more read-bound** (86% → 90%) — the byte term that Phase 3 (adaptive
precision) attacks.

(Both figures: `python3 tools/plot_phase1b.py`. The 8-thread decode optimum is a methodology finding;
it stays as the table above, not a figure.)

### Conclusion
On the committed int8 tier, decode is **~1.65 s/tok and ~90% expert-read** in the offloaded regime —
read dominates even harder than at Q4. Phase 2 (resident cache) turns the repeated 1668.9 MB/tok
re-reads into hits; Phase 3 (adaptive precision) cuts the bytes of the misses that remain.

## Phase 2: resident expert cache (LCU)

Phase 1b showed decode is **read-bound**: with no cache, every token re-reads ~1.9 GB of expert
slices. Phase 2 adds a **resident, global DRAM cache** of expert slices (one slot = one expert's
gate+up+down; key = `(layer, expert)`), with the paper's **Least Costly Used** eviction (Eq. 4). In
this single-precision tier the cost term of Eq. 3 is dormant (`C_t = H_t`), so LCU here is
use-frequency plus a layer-distance recency bonus. The cache buffer *is* the `mul_mat_id` expert
stack; only a **miss** reaches flash. The LCU-vs-LRU/LFU/FLD comparison is a mixed-precision
miss-*penalty* metric and belongs to Phase 3 (see `docs/moe-apex.md` §4).

### Setup
- Same model/box/regime as Phase 1b: **Qwen3-30B-A3B Q8_0**, CPU, **8 threads**, `--ctx 2048`,
  greedy, **64 decode steps** (longer than Phase 1b's 15 so the cache reaches steady state; the
  prompt's prefill warms it first). One ~40-token prompt — indicative, not a tuned benchmark.
- **`--cold-reads` is the experimental control**, not a slow-device simulation: it drops each missed
  slice from the OS page cache (`posix_fadvise DONTNEED`) so the **LCU cache of size `C` is the only
  cache**. Without it the page cache would confound the measurement.
- **Independent variable: cache capacity `C`** (`--cache-experts`), swept over
  {0, 256, 512, 1024, 2048, 4096} slots. `C=0` is the Phase 1b no-cache anchor. One expert slot is
  **4.78 MiB** (measured as `cache_bytes / C`), so the run reads each missed expert as one 4.78 MiB
  slice. Policy is fixed (LCU); the token stream is fixed across all `C`.
- The cache is **deterministic**: hit/miss counts are byte-identical across repeated runs, so the
  hit rate needs a single run; decode ms/tok varied <1.5% run-to-run, so `C ≤ 512` use the median of
  3 and `C ≥ 1024` a single run.

The result splits on two axes. **Axis A (mechanism)** — hit-rate vs. capacity — is
hardware-independent and deterministic: it transfers to a slower edge device unchanged. **Axis B
(this box)** — decode ms/tok vs. capacity — is Axis A's hit-rate projected onto this NVMe's
bandwidth, and is where the Phase 1→2 speedup lives (as the gap from `C=0`).

### Axis A — reuse capture (hardware-independent)

| capacity `C` | DRAM | decode hit-rate | flash read/tok |
|-------------:|-----:|----------------:|---------------:|
| 0 (no cache) | —      | 0%        | 1925 MB (full re-read) |
| 256          | 1.3 GB | **31.3%** | 1322 MB |
| 512          | 2.6 GB | **47.2%** | 1016 MB |
| 1024         | 5.1 GB | **67.4%** | 627 MB |
| 2048         | 10.3 GB| **88.9%** | 214 MB |
| 4096         | 20.5 GB| **96.9%** | 60 MB |

![Hit-rate and flash bytes vs. capacity](images/phase2_hitrate.png)

The model's expert reuse is **highly cacheable**: 5.1 GB (1024 slots, ~8% of the 6144 experts)
already captures two-thirds of the per-token re-reads, and flash traffic falls in lock-step with the
hit rate. This is the portable Phase 2 result — on a slower edge device the *hit rate at a given
capacity is identical*; only its time value (Axis B) changes.

### Axis B — decode latency on this box (offloaded, cold reads)

| capacity `C` | ms/tok | speedup | expert load | expert compute | non-expert |
|-------------:|-------:|--------:|------------:|---------------:|-----------:|
| 0 (no cache) | **1653** | 1.0×  | 1475 (89%) | 121 | 54 |
| 256          | 1132   | 1.5×    | 963        | 108 | 48 |
| 512          | 896    | 1.8×    | 744        | 102 | 47 |
| 1024         | 587    | 2.8×    | 455        |  88 | 43 |
| 2048         | 254    | 6.5×    | 159        |  58 | 35 |
| 4096         | **143**| **11.6×** | 62 (43%) |  48 | 32 |

![Decode ms/tok vs. capacity](images/phase2_latency.png)

(`C=0`'s 1653 ms/tok reproduces Phase 1b's ~1.65 s/tok cold baseline — the harness is consistent.)

### Reading
- **The cache removes the bottleneck Phase 1 identified.** The expert-load bucket collapses from
  **1475 ms (89% of the token)** to **62 ms (43%)**. At `C=4096` decode is **no longer read-bound** —
  compute + non-expert (80 ms) now outweigh the read (62 ms). The whole premise of Phase 1 ("decode
  is read-bound") is something the cache, given enough DRAM, *dissolves*.
- **ms/tok is hit-rate projected through this box's storage**, not an independent finding:
  `ms ≈ compute_floor + (1 − hit) × bytes × (1/bandwidth)`. The load bucket tracks `(1 − hit)`
  almost exactly (1475 → 62 ms as hit goes 0 → 97%). Compute also shrinks (121 → 48 ms) because
  fewer reads mean less memory-bandwidth contention — a second-order win.
- **Edge relevance lives in the small-`C` points.** `C=4096` (20.5 GB) is most of this box's RAM,
  not an edge budget. The edge-relevant operating points are `C=256…1024` (1.3–5.1 GB → 1.5–2.8×),
  and the curve is concave (diminishing returns). Crucially, on slower edge storage the *same* hit
  rates would buy a *larger* ms speedup, since each avoided miss costs more — so Axis A understates
  the edge benefit.

### Correctness
The cache is a pure loading optimization — same experts, same combine, only de-duplicated reads — so
output must be bit-identical to the no-cache path. Verified two ways: **byte-identical
`eval_logprobs`** on the tiny fixture (cache off vs. `C=8`/`C=16`, `cmp` clean), and **identical
64-token greedy generation** on the real model across `C=0`, `512`, `4096`. Eviction quality affects
only the miss count (flash bytes), never the result.

### Caveats
- One prompt, one greedy trajectory; hit rates are for this token stream (Phase 1's caveat stands).
- CPU compute; a GPU would shrink the compute floor and make the cache's read-elimination an even
  larger share of the win.
- Hit rate is measured at 64 decode steps from a prefill-warmed cache; very short generations pay
  more first-touch misses.
- Absolute flash MB anchors on the directly-measured slot (4.78 MiB); the decisive cross-check is
  the baseline decode ms/tok (1653 here vs. ~1650 in Phase 1b).

(Figures: `python3 tools/plot_phase2.py --json-dir <sweep-dir>`; the sweep is six `--cache-experts`
points under `--cold-reads`, metrics emitted via `--metrics-json`.)

### Conclusion
A resident LCU cache turns Phase 1b's repeated ~1.9 GB/tok re-reads into hits: **5 GB of DRAM →
67% hit / 2.8×**, and at large capacity decode stops being read-bound entirely (**96.9% hit /
11.6×**, load down to 43% of the token). The portable result is the hit-rate-vs-capacity curve;
the ms/tok is its value on this NVMe. Phase 3 (adaptive precision) attacks the **bytes of the
misses that remain** — and is where LCU's cost-asymmetry (and its comparison vs. LRU/LFU/FLD)
finally becomes live.
