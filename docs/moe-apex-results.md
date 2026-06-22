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
