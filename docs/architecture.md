# EdgeMoE architecture

A minimal C++17 inference engine for running **MoE (Mixture-of-Experts) decoder LLMs** on
DRAM-constrained edge devices. The core idea is **expert offloading**.

## 1. Design core

In an MoE model most of the parameters live in the experts, but each token activates only
the small top-k set the router picks. Attention, norms, the router, embeddings, and the LM
head are small and reused on every token. Therefore:

- **All non-expert weights stay resident in DRAM** (loaded once at init).
- **Only the experts are offloaded to flash.** Each token, after the router picks the top-k,
  only those expert slices are read from flash with `pread` and computed/combined with
  `ggml_mul_mat_id`. A single decode step reads only `n_expert_used` experts per layer
  (e.g. 8/128).

There is **no** code path for offloading attention or any non-expert weight. Because expert
selection is data-dependent and unknown before the router, there is no cross-layer expert
prefetch either (speculation is out of scope).

Target models (fixed): Qwen3-30B-A3B (currently implemented), Gemma 4 26B-A4B, Qwen3.6-35B-A3B.

## 2. Split the layer at the router

Expert selection can only be known by running the router on the post-attention hidden.
So each MoE layer is run as **two ggml graph submissions** with a host readback in between.

1. **Graph A (attention + router)** — RMSNorm → attention (resident Q/K/V/O, Qwen3 per-head
   q/k-norm, NEOX RoPE, GQA, manual KQ/softmax/KQV over the FP16 KV cache) → write the
   residual back into the persistent hidden → `ffn_norm` → router matmul (`ffn_gate_inp`) →
   softmax → top-k. Reads `selected_experts [k,T]` (int32) and the full `probs [n_expert,T]`
   back to host.
2. **Host stage** — compute the union (distinct set) of experts the tokens selected, and
   `pread` each expert's gate/up/down slice from flash into a compacted staging buffer.
   Build an `ids` tensor that remaps the original expert ids to compacted indices. The
   combine weights come from normalizing `probs[selected]`.
3. **Graph B (experts)** — recompute `ffn_norm(hidden)` → `mul_mat_id(gate/up, staging, ids)`
   → SwiGLU (silu(gate)·up) → `mul_mat_id(down, staging, ids)` → multiply by the per-expert
   weight → sum the k experts → residual. The persistent hidden now holds the final layer
   output.

In decode (a single token) the union is exactly `n_expert_used` experts — the key benefit of
offloading. In prefill (T tokens) the union can grow up to `n_expert`, and the staging buffer
is sized for the worst case (one layer's worth of experts) while only the actual union is read.

## 3. Expert slice offset

Expert tensors are stored 3D as `[n_embd, n_ff_exp, n_expert]` with the expert dimension
outermost (ne[2]), so each expert is a contiguous trailing slice. Therefore

```
offset of expert i = file_offset + i * (byte_size / n_expert)
```

Expert stacks are detected by **structure, not name**: `n_dims == 3 && ne[2] == n_expert`.
(This avoids misclassifying a 1D tensor such as `ffn_norm_exps.weight`, which shares the
`_exps.weight` name suffix but is a norm scale, not a weight stack to offload.)

## 4. Components

| Component | Role |
|----------|------|
| `ModelConfig` | MoE hyperparameters pulled from the GGUF KV (layer/head/expert counts, `n_ff_exp`, rope_theta, etc.). No dense-FFN fields |
| `ModelManifest` | GGUF parsing → `ModelConfig` + per-tensor `TensorMeta` (shape/type/offset, expert-stack stride). Fails explicitly if not MoE |
| `ResidentWeights` | Loads all non-expert tensors into a single backend buffer once. The graph references them directly and the allocator skips them as external |
| `ExpertStore` | `pread`s the router-selected expert slices from flash into a compacted buffer. `compact_experts()` builds the distinct set + remap. Tracks `bytes_read` |
| `KVCacheManager` | FP16 K/V per layer (`[n_kv_heads·head_dim, max_seq_len]`), uniform GQA |
| `BlockExecutor` | Owns the persistent hidden + gallocr + ExpertStore. `embed` → per-layer Graph A/B → `compute_logits`. `forward()` is one full forward for a position |
| `InferenceSession` | Owns the backend and all components. Generates with a prefill (chunked) + decode loop. Records `Telemetry` |
| `Tokenizer`/`Sampler` | GGUF-native BPE/SPM tokenizer and sampler. A separate support library |
| `Telemetry` | Resident-weight load time/DRAM size, KV size, prefill/decode time, per-token expert flash I/O |

Qwen3 is implemented concretely in `BlockExecutor`. The `ModelArch` abstraction seam is
extracted only when the second model (Gemma 4) actually arrives.

## 5. Graph lifecycle (ggml backend API)

Each graph stage follows the same pattern.

```
ctx = ggml_init(no_alloc=true)          // tensor metadata only
... build the graph (resident weights/KV/hidden are external; pos/mask/staging are input) ...
ggml_gallocr_alloc_graph(galloc, gf)    // allocate intermediates + inputs
ggml_backend_tensor_set(...)            // feed pos/mask/staging/ids/weights inputs
ggml_backend_graph_compute(backend, gf)
ggml_backend_tensor_get(...)            // read outputs back (selected/probs/logits)
ggml_free(ctx)                          // free only the metadata; persistent buffers survive
```

- **persistent**: the `ResidentWeights` buffer, `KVCacheManager` tensors, hidden-state tensor.
  They live for the whole session, so gallocr treats them as external.
- **gallocr**: dedicated to intermediates + per-graph inputs (pos/mask/staging). Reused
  across graphs.
- The KV write (cpy) nodes are expanded before the cache reads to fix node execution order.

## 6. Memory model

Always resident: non-expert weights + KV cache + persistent hidden (small). The expert
staging is one layer's worth (reused). During decode the amount read from flash is only
`n_expert_used` experts per layer. These two numbers (resident DRAM, per-token expert I/O)
are exposed via `Telemetry`.

## 7. Build / test

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release           # CPU (default)
cmake .. -DCMAKE_BUILD_TYPE=Release -DEDGEMOE_CUDA=ON   # Jetson
cmake --build . -j
./build/edgemoe_test                          # verifies the tiny qwen3moe fixture
```

`tests/create_test_gguf.py` generates a tiny qwen3moe GGUF + a numpy reference. The
single-token forward is verified exactly with attention reduced to the V/O path and no RoPE
(layer outputs / router selection / logits / greedy argmax all match), and the multi-token
path is verified structurally + against a reference engine.

## 8. Verified scope and future work

Verified (tiny fixture): manifest/expert offsets, resident load, KV, Graph A (single-token
exact + multi-token structure), expert I/O byte-identical, Graph B layer outputs, full
forward logits/argmax, greedy generation determinism, telemetry.

Future (out of scope): the `ModelArch` seam + Gemma 4 (shared expert, sliding window,
dense/MoE mix), Qwen3.6, prefill chunking optimization, CUDA backend, hot-expert caching /
speculative prefetch.
