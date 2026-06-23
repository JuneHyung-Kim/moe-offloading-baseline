# Adaptive-precision expert offloading (MoE-APEX prototype)

This document describes an **opt-in extension** to the engine that implements adaptive-precision
expert offloading, prototyped from the paper *MoE-APEX: An Efficient MoE Inference System with
Adaptive Precision Expert Offloading* (ASPLOS 2026). The goal is to validate the paper's three
mechanisms and its accuracy claim on this engine, for the **memory-constrained edge + flash
offloading** setting.

The default engine path (single precision, no expert cache, read every selected expert from flash
each token — see `docs/architecture.md`) is **preserved unchanged** as the comparison baseline.
Everything here is gated behind `ApexConfig` and is off by default.

## 1. Target setting

The engine targets an edge device with **two memory tiers**: a small DRAM (holds all non-expert
weights, the KV cache, and — when enabled — an expert cache) and a large but slow **flash/SSD**
that holds the offloaded experts. Every expert cache miss therefore costs a slow flash read; there
is no fast intermediate RAM tier. This is exactly where offloading hurts most and where the
adaptive-precision approach has the most headroom: on such a device, expert *loading* dominates
inference time (loading one expert can be ~20x its compute), so reducing and hiding loads is the
whole game.

Development starts CPU-centric (fast iteration); the mechanisms are device-agnostic and portable to
a GPU compute path later. On a dev box we cannot make the local SSD slower, so we instead **bracket**
the regimes by toggling the OS page cache: warm reads are served from the page cache (DRAM — the
"experts fit in fast memory" upper bound), and `--cold-reads` drops each slice after reading
(`posix_fadvise(... DONTNEED)`) so reads miss the cache and reach the actual storage device (the
offloaded case). A real edge device with slower storage sits at or beyond the cold measurement.

## 2. The three mechanisms

### 2.1 Token-level dynamic loading (adaptive precision)

The router's gating weights are a cheap, accurate proxy for an expert's contribution to the output
(the gating-output magnitude correlates ~0.99 with the true expert-output magnitude). So, for the
experts a token selects, rank them by descending gating weight `||G(x)_e||` and compute a cumulative
"unimportance" score:

```
s_e_i = sum_{j < i} ||G(x)_e_j||        (s of the top-ranked expert = 0)
```

On a **cache miss**, the score decides which precision to load:

| score range            | action          |
|------------------------|-----------------|
| `s <= T1`  (def. 0.6)  | load **high** precision |
| `T1 < s <= T2` (0.9)   | load **low** precision  |
| `s > T2`               | **skip** the expert     |

The top-ranked expert is always kept high precision. High precision is the model's native quant
(e.g. float16); low precision is a much smaller requantized copy (the paper uses int2; this
prototype uses the lowest quantization type ggml provides, noting the bit-width gap). Lower
precision reads fewer bytes from flash — on a bandwidth-bound device, fewer bytes means proportionally
less load time. This is expected to be the dominant lever in the edge/flash setting.

The thresholds were tuned in the paper for an 8-expert / top-2 model; the target models here use
many more experts and a larger top-k, so the score distribution differs and `T1`/`T2` need
recalibration.

### 2.2 Layer-level prefetching

Hidden states (and thus router inputs) of consecutive layers are highly similar, so the current
layer's router input predicts the next layers' selected experts well (top-1 prediction accuracy
~96% for the next layer, decaying with distance). The predictor stacks the gate matrices of the
next `p` layers and computes their top-k in a single matmul + top-k, then preloads the predicted
experts and marks them non-evictable in the cache.

Open question for the edge/flash setting: a single layer's compute is far smaller than one expert
load, so prefetching only one layer ahead cannot hide a load behind compute. Effective hiding
requires issuing reads several layers ahead, but prediction accuracy falls with distance — a
trade-off this prototype measures directly.

### 2.3 Sequence-level cost-aware caching (LCU)

A fixed-capacity expert cache in DRAM, with high- and low-precision experts in **separate caches**.
Replacement uses a cost that accounts for the asymmetric miss penalty of the two precisions:

```
C_t = H_t + (B_l / B_h) * L_t                       (Eq. 3)
```

where `H_t`/`L_t` are the high-/low-precision use counts of expert `t` in the current sequence and
`B_l/B_h` is the low/high bit-width ratio (a low-precision miss is cheaper to refill, so it is
weighted down). The eviction priority adds a recency-by-layer-distance bonus for experts used in the
previous forward pass:

```
p_t = C_t / T + 1 / D_t      if t was used last forward pass
p_t = C_t / T                otherwise                          (Eq. 4)
D_t = (l_t - l_i + l_n) % l_n + delta   (delta = 0.1)
```

`T` is the current token count (normalizer), `l_i` the current layer, `l_t` the layer of expert `t`,
`l_n` the layer count. The expert with the lowest priority is evicted. Records reset at the start of
each sequence.

Open question: on a small edge DRAM, and with many experts spread across a large top-k, the
achievable hit-rate ceiling is lower than in the paper's larger-memory setup; this prototype measures
it.

## 3. Mapping onto the engine

- The backend-agnostic design (everything goes through a `buft` and `ggml_backend_tensor_set/get`)
  means the same code runs on CPU now and a GPU compute path later.
- Today `BlockExecutor::run_experts` (`src/executor.cpp`) compacts the selected experts
  (`compact_experts`, `src/expert_store.cpp`), `pread`s each from flash into a per-token staging
  buffer, and runs one `ggml_mul_mat_id`. This is on-demand streaming with **no cache**.
- The cache generalizes `compact_experts`' remap from a per-token staging set to a **persistent
  cache of expert slots**: the cache buffer *is* the `mul_mat_id` expert stack, and the `ids` tensor
  maps each token's selected expert to the slot that holds it. A `ggml` tensor has a single type, so
  high- and low-precision caches are separate tensors → one `mul_mat_id` per precision, then sum
  (this is where the paper's "separate precision caches" structure comes from).
- Reused: `compact_experts`, `ModelManifest::expert_offset`, `InferenceSession::eval_logprobs`
  (accuracy delta vs. baseline).

## 4. Roadmap (research-first)

1. **Measurement baseline (no new mechanism).** Instrument decode into file-read / expert-compute /
   non-expert-compute; compare warm (page cache) vs. cold (`--cold-reads`, page-cache miss →
   device) reads; report the load:compute ratio (the headroom).
2. **Expert cache (LCU).** A persistent, global DRAM slot pool (one slot = one expert's
   gate/up/down; key = `(layer, expert)`) that *is* the `mul_mat_id` expert stack, with LCU
   eviction (Eq. 4). Single precision here, so the cost term of Eq. 3 is dormant (`C_t = H_t`): LCU
   reduces to use-frequency plus the layer-distance recency bonus. Measure the hit-rate ceiling vs.
   cache capacity and the decode speedup from eliminating re-reads. Correctness gate: byte-identical
   logprobs vs. the no-cache baseline (the cache changes only which bytes are re-read, not the math).
   The LCU-vs-LRU/LFU/FLD/Random comparison is **not** here — it is a mixed-precision *miss-penalty*
   metric (the paper's Fig. 21 / §5.6.3), so it lives in step 3 where the cost asymmetry is live.
3. **Adaptive precision.** Low-precision sidecar generator; two-source `ExpertStore`; score-based
   high/low/skip on miss; per-precision caches and matmuls. Now the cost term of Eq. 3 is live, so
   this is where LCU is compared against LRU/LFU/FLD/Random on cache miss *penalty* (Fig. 21 /
   §5.6.3). Measure flash-byte reduction and accuracy delta.
4. **Prefetching.** Stacked prediction + background prefetch + non-evict marking; measure the
   overlap limit and multi-layer-ahead strategy.
5. **Validation.** Correctness on the tiny fixture (`eval_logprobs` delta; byte-identical when all
   experts are forced high precision); relative speedup / hit-rate / flash bytes / accuracy (<1%
   target) on a real model vs. baseline. Later: real edge hardware and a GPU compute path.

Metrics are reported through `Telemetry`. Each step is verified by its own metric before moving on.
