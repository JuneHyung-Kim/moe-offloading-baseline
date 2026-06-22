# Backlog (items found in review, deliberately not fixed yet)

An accumulation of items confirmed by code review. The happy path (correct behavior on the
real model) has no bugs; the items below are robustness, principle-alignment, and cleanup.
Format: location / symptom / impact / suggestion.

## Robustness & correctness (latent)

### 1. State is not reset when `generate()` is called again
- Location: `src/session.cpp` `generate()` / `pos_`
- Symptom: `pos_` is only zeroed in `init()`/`destroy()`. Calling `generate()` twice on the
  same session appends the second prompt after the previous KV context. Telemetry is also
  mixed: `prefill_ms`/`decode_*` use `+=` while `expert_bytes` uses `=`, so values blend
  across runs.
- Impact: the API shape looks reusable, but from the second call on it silently decodes with
  the wrong context, and `pos_` keeps growing into a spurious 'context overflow'. The current
  CLI/test always use a fresh session, so it does not trigger.
- Suggestion: add `reset()` (or reset `pos_`/`kv_` + per-run telemetry at the start of
  `generate()`), after deciding clearly whether multi-turn continuation is intended.

### 2. Silent fallback for required GGUF hyperparameters
- Location: `src/manifest.cpp` typed KV getters, `head_dim` fallback (`n_embd/n_heads`)
- Symptom: when `attention.key_length` is absent, `head_dim` falls back to `n_embd/n_heads`,
  but for Qwen3 that is 2048/32=64 ≠ the actual 128 → silently wrong. `kv_u32` also returns
  the fallback 0 if the key is not UINT32 (e.g. INT32) → could reject a valid model as 'not
  MoE' or proceed with a 0 dimension.
- Impact: violates the project's fail-loud / no-silent-fallback principle. Does not trigger
  on the target models because all keys are present.
- Suggestion: fail explicitly when a required key is absent or has the wrong type. If
  `n_embd % n_heads != 0` and `key_length` is missing, fail loudly.

### 3. KV store→read order depends on expand order, not on data dependency
- Location: `src/executor.cpp` `run_attn_router` (KV cpy vs Kc/Vc read)
- Symptom: there is no ggml producer→consumer edge between the cache write (cpy) and the read
  (view). Correctness relies only on expanding the store first + in-order node execution.
- Impact: correct on the current CPU and single-graph CUDA. But it is an implicit invariant
  for the `-DEDGEMOE_CUDA=ON` target, and could break if the expand order changes or the
  scheduler changes.
- Suggestion: pin the invariant with a comment, or restructure to make the dependency explicit
  if possible.

### 4. Graph A ctx tensor budget is a fixed 128, independent of node count
- Location: `src/executor.cpp` `run_attn_router` `ip.mem_size`
- Symptom: currently ~45 tensors so the fixed constant 128 is safe, but it is hardcoded. A
  future attention variant (Gemma 4 / Qwen3.6) that exceeds it would make `ggml_new_tensor`
  return null → null deref crash on the next op.
- Suggestion: tie it to the node count, or check the allocation failure explicitly.

## Cleanup (cleanup / efficiency / altitude)

### 5. Tensor identity reconstructed from strings every token and layer
- Location: `src/executor.cpp` `run_experts`/`w()` (`"blk."+to_string(layer)+...`)
- Symptom: tensor pointers that are fixed for the whole session are re-resolved every token
  and every layer via string concat + map find.
- Suggestion: resolve `TensorMeta*`/`ggml_tensor*` once into a per-layer struct at init.

### 6. Duplicated `read_exact` pread loop
- Location: `src/expert_store.cpp` + `src/resident_weights.cpp`
- Symptom: the same pread short-read loop is copied verbatim in two places.
- Suggestion: a single shared helper (`pread_exact`).

### 7. Graph-submission boilerplate duplicated four times
- Location: `src/executor.cpp` embed/compute_logits/run_attn_router/run_experts
- Symptom: no_alloc ctx → gallocr_alloc_graph → graph_compute → free + error logging are
  nearly identical four times, with the overhead constants (8/8/128/64+4k) scattered.
- Suggestion: consolidate into a small RAII/helper.

### 8. `--tokens` parsing uses `atoi`
- Location: `src/main.cpp` `parse_token_ids`
- Symptom: a non-numeric item silently becomes 0. No vocab-range check.
- Impact: the cross-engine evaluation path cannot catch injection of wrong ids.
- Suggestion: strict parsing + range check, error on failure.

### 9. Decode telemetry not fully accounted
- Location: `src/session.cpp` `generate()`
- Symptom: the first sample right after prefill is counted in neither prefill nor decode. With
  `max_new=1`, `decode_steps=0` so the Decode line disappears even though a token was generated.
- Suggestion: define per-token accounting consistently.

### 10. Router `probs` read back in full
- Location: `src/executor.cpp` `run_attn_router`
- Symptom: the whole `[n_expert, n_tokens]` is read to host but only k per token are used
  (128 vs 8).
- Impact: the bytes are small relative to expert I/O, but it is unnecessary work on the hot path.
- Suggestion: in-graph `get_rows(probs, selected)` to transfer only `[k, n_tokens]`.
