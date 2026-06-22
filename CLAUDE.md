# CLAUDE.md

This file guides Claude Code when working in this repository.

## Project Overview

**moe-offloading-baseline** is a minimal C++17 inference engine for running **MoE (Mixture-of-Experts)
decoder-only LLMs** on DRAM-constrained edge devices, built around **expert offloading**:

- **All non-expert weights are resident in DRAM**, loaded once at init (embeddings,
  attention, norms, router `ffn_gate_inp`, LM head).
- **Only experts are offloaded** to flash. Each token, after the router picks the top-k
  experts, the engine reads *only those expert slices* from flash via `pread`, computes them
  with `ggml_mul_mat_id`, and combines. A decode step reads `n_expert_used` experts per
  layer (e.g. 8/128) instead of the whole model.

There is **no** code path for offloading attention or any non-expert weight, and no
cross-layer weight prefetch (expert selection is data-dependent, so it cannot be known
ahead of the router without speculation — deliberately out of scope).

**Target models (fixed):** Qwen3-30B-A3B (current), Gemma 4 26B-A4B, Qwen3.6-35B-A3B.

## Key mechanism: split the MoE layer at the router

Each MoE layer runs as **two ggml graph submissions** with a host readback between them:

1. **Graph A** — RMSNorm → attention (resident Q/K/V/O, GQA, RoPE, Qwen3 per-head q/k-norm)
   → residual → `ffn_norm` → router matmul → softmax → top-k. Reads back
   `selected_experts [k,T]` + `weights [k,T]` to host.
2. **Host** — collect the unique expert ids, `pread` each expert's gate/up/down slice from
   flash into a compacted staging buffer, build a remapped `ids` tensor.
3. **Graph B** — `ffn_norm` → `mul_mat_id(gate/up)` → SwiGLU → `mul_mat_id(down)` →
   weight & sum → residual.

Per-expert flash offset: expert tensors are 3D `[n_embd, n_ff_exp, n_expert]` with the
expert dim outermost, so **expert i is at `file_offset + i * (byte_size / n_expert)`**.

## Build / Test

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release            # CPU (default; macOS / Raspberry Pi dev)
cmake .. -DCMAKE_BUILD_TYPE=Release -DEDGEMOE_CUDA=ON   # Jetson
cmake --build . -j$(sysctl -n hw.ncpu 2>/dev/null || nproc)
./build/edgemoe_test
```

Binaries: `edgemoe_test` (test harness), `edgemoe_infer` (CLI).

## Layout

- `include/edgemoe/`, `src/` — engine. Sources are added incrementally as each component lands.
- `src/support/` — tokenizer/sampler (separate concern, own build target).
- `extern/ggml/` — hard copy of ggml from llama.cpp (commit `e5f070a`, see
  `extern/ggml/SYNC_INFO`), not a symlink. Provides `ggml_mul_mat_id`, top-k, the backend
  API, and `ggml_gallocr`.
- `tests/` — `create_test_gguf.py` (tiny qwen3moe fixture + numpy reference) and
  `test_main.cpp`.
- `docs/architecture.md` — written as components land.

## Conventions

- C++17, CPU by default, optional CUDA via `-DEDGEMOE_CUDA=ON`. Namespace `edgemoe`.
- Documentation and code identifiers in English.

## Coding rules

- **Simplicity first / no over-engineering** — start with the simplest implementation that
  works. Do not build abstractions or extension points that are not needed yet. Cases
  outside MoE/expert (such as attention offload) must not exist in the code. That said,
  respect natural responsibility boundaries.
- **Small, feature-sized units** — every change is an independently verifiable small unit.
- **No fallback abuse / root cause first** — instead of silent default fallbacks, find the
  cause and fail explicitly.
- Implement Qwen3 concretely first. Extract the `ModelArch` abstraction only when the
  second model (Gemma 4) actually arrives (do not build it ahead of time).
- Do not use internal terms that an outside reader cannot understand (other project names,
  task-step numbers, etc.) in code, comments, or docs. Write so the repository is
  understandable on its own.
