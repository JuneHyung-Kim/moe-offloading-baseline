# moe-offloading-baseline

A minimal C++17 inference engine for running **MoE (Mixture-of-Experts) decoder LLMs** on
DRAM-constrained edge devices. The core idea is **expert offloading**.

> Runs an 18.5 GB MoE model on a 16 GB RAM machine with **~1.6 GB resident**.

## Idea

In an MoE model most of the parameters live in the experts, but each token activates only
the small top-k set the router picks. Attention, norms, the router, embeddings, and the LM
head are small and reused on every token. So this engine:

- Keeps **all non-expert weights resident in DRAM** (loaded once at init).
- **Offloads only the experts to flash.** Each token, after the router picks the top-k, only
  those expert slices are read from flash with `pread` and computed/combined with
  `ggml_mul_mat_id`. A single decode step reads only `n_expert_used` experts per layer
  (e.g. 8/128).

There is no code path for offloading attention or any non-expert weight. Because expert
selection is data-dependent and unknown before the router, there is no cross-layer prefetch
either.

Each MoE layer runs as **two ggml graph submissions split at the router**, with a host
readback in between: (A) attention + router top-k → read the selected experts back to host,
(B) load only the selected experts from flash and compute/combine the expert FFN. See
[docs/architecture.md](docs/architecture.md) for details.

## Results

Running the real **Qwen3-30B-A3B (Q4_K_M, 18.5 GB)** on a 16 GB RAM Mac (CPU):

| Prompt | Output | peak RSS |
|---|---|---|
| `The capital of France is` | ` Paris. The capital of Italy is Rome.` | 1615 MB |
| `What is 17 plus 25? Answer:` | ` 42` | 1817 MB |
| `The opposite of hot is` | ` cold.` | 1595 MB |

```
=== Telemetry ===
  Resident weights : 951.3 MB loaded in 330.6 ms
  KV cache         : 24.0 MB
  Always-resident  : 975.3 MB (weights + KV)
  Expert I/O       : 825.55 MB/tok from flash   (8/128 experts per layer)
```

Of the full 18.5 GB, only ~0.8 GB per token is read from flash, and memory stays pinned at
~1 GB.

## Build

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release             # CPU (default; macOS / Raspberry Pi)
cmake .. -DCMAKE_BUILD_TYPE=Release -DEDGEMOE_CUDA=ON   # Jetson
cmake --build . -j$(sysctl -n hw.ncpu 2>/dev/null || nproc)
```

ggml is vendored as a hard copy under `extern/ggml/`, so there is no external dependency to
fetch.

## Run

```bash
./build/edgemoe_infer --model path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
    --prompt "The capital of France is" -n 16 --temp 0 --ctx 256
```

| Option | Description |
|---|---|
| `--model PATH` | GGUF path |
| `--prompt TEXT` | Prompt |
| `-n, --n-predict N` | Number of tokens to generate (default 64) |
| `--temp T` | Sampling temperature, 0 = greedy (default 0) |
| `--top-k`, `--top-p`, `--seed` | Sampling parameters |
| `--ctx N` | Max sequence length (default model context) |
| `--chat` | Apply the model's chat template (when present) |
| `--tokens "a,b,c"` | Feed token ids directly (for comparison against another engine) |

stdout = generated text, stderr = streaming + telemetry.

## Test

```bash
./build/edgemoe_test            # verifies against tests/tiny_qwen3moe.gguf
```

`tests/create_test_gguf.py` generates a tiny qwen3moe GGUF + a numpy reference (`pip install
gguf numpy`). The single-token forward matches the numpy reference exactly
(attention / router / expert FFN / logits / greedy argmax), and the expert slices are
verified byte-identical to the file.

## Layout

```
include/edgemoe/   engine headers
src/               engine implementation
src/support/       tokenizer / sampler (separate target)
extern/ggml/       ggml hard copy (llama.cpp e5f070a)
tests/             tiny fixture generator + harness
docs/              architecture.md, backlog.md
```

| Component | Role |
|---|---|
| `ModelManifest` | GGUF parsing → hyperparameters + tensor metadata (+ expert slice offsets) |
| `ResidentWeights` | Loads the non-expert tensors into DRAM once |
| `ExpertStore` | Loads the router-selected expert slices from flash |
| `KVCacheManager` | FP16 per-layer K/V |
| `BlockExecutor` | Per-layer Graph A/B + embed + logits |
| `InferenceSession` | Owns the backend and components; runs prefill + decode generation |
| `Telemetry` | Resident DRAM, load time, per-token expert I/O |

## Status

- **Implemented & verified**: Qwen3-30B-A3B (qwen3moe). Numerically verified on the tiny
  fixture + correct behavior on the real model. Verified on CPU.
- **Planned targets**: Gemma 4 26B-A4B, Qwen3.6-35B-A3B (extract the `ModelArch` seam +
  shared expert / sliding-window, etc.).
- Known cleanup and robustness items are in [docs/backlog.md](docs/backlog.md).

## License

This project's own code is released under the MIT License; see [LICENSE](LICENSE).
`extern/ggml/` is vendored from llama.cpp/ggml and is covered by its own MIT license; see
[extern/ggml/LICENSE](extern/ggml/LICENSE).
