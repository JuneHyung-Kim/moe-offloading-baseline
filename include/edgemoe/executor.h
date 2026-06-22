#pragma once

#include <cstdint>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "edgemoe/expert_store.h"
#include "edgemoe/kv_cache.h"
#include "edgemoe/manifest.h"
#include "edgemoe/resident_weights.h"

namespace edgemoe {

// Result of the router stage: for each token, the top-k expert ids and their
// normalized combine weights. Layout is token-major with k inner, i.e. slot j of
// token i is at index i*k + j. This is exactly what the expert stage consumes.
struct AttnRouterResult {
    int n_tokens = 0;
    int k        = 0;  // n_expert_used
    std::vector<int32_t> selected;  // [n_tokens * k] expert ids
    std::vector<float>   weights;   // [n_tokens * k] combine weights
};

// Runs the per-layer forward. This component currently builds Graph A only:
// RMSNorm -> attention (writes KV) -> residual write-back to the persistent
// hidden state -> ffn_norm -> router top-k. The expert stage (Graph B) is added
// next. Qwen3 is wired concretely here; the architecture seam is extracted when
// a second model arrives.
class BlockExecutor {
public:
    BlockExecutor() = default;
    ~BlockExecutor() { destroy(); }

    BlockExecutor(const BlockExecutor&) = delete;
    BlockExecutor& operator=(const BlockExecutor&) = delete;

    bool init(const ModelManifest& manifest, const ResidentWeights& resident,
              KVCacheManager& kv, const std::string& gguf_path, ggml_backend_t backend,
              ggml_backend_buffer_type_t buft, int max_tokens, int n_threads = 4);
    void destroy();

    // Force cold (page-cache-missing) reads on the expert store (benchmarking).
    void set_cold_reads(bool c) { experts_.set_cold_reads(c); }

    // Persistent hidden state I/O ([n_embd * n_tokens] floats, token-major).
    void set_hidden(const float* data, int n_tokens);
    void get_hidden(float* out, int n_tokens) const;

    // Graph A for one layer. On success the persistent hidden holds the
    // post-attention residual, and `out` holds the router selection.
    bool run_attn_router(int layer, int n_tokens, int start_pos, AttnRouterResult& out);

    // Graph B for one layer: load the selected experts from flash, run the
    // SwiGLU expert FFN via mul_mat_id over the compacted buffer, combine by the
    // router weights, and add the residual. On success the persistent hidden
    // holds the full layer output.
    bool run_experts(int layer, const AttnRouterResult& sel);

    // Embedding lookup: fill the persistent hidden with the rows of token_embd
    // for `tokens` (dequantized to FP32 for quantized embeddings).
    bool embed(const int32_t* tokens, int n_tokens);

    // Full per-position forward over every layer: embed -> (Graph A + Graph B)
    // per layer. Writes K/V at `start_pos`; the persistent hidden ends holding
    // the final hidden states.
    bool forward(const int32_t* tokens, int n_tokens, int start_pos);

    // Final RMSNorm + LM head for one position of the persistent hidden.
    // Writes vocab_size logits to `out`.
    bool compute_logits(float* out, int token_pos);

    // Cumulative bytes read from flash for offloaded experts (telemetry).
    size_t expert_bytes_read() const { return experts_.bytes_read(); }

    // Cumulative wall-clock split (telemetry), accumulated across every forward
    // call. The session snapshots these around the decode loop to isolate the
    // per-token decode breakdown (the load:compute ratio that bounds how much an
    // expert cache / mixed precision / prefetch can help).
    //   expert_load_ms     : flash read + stage of the selected expert slices
    //   expert_compute_ms  : Graph B (expert SwiGLU matmuls)
    //   nonexpert_compute_ms : Graph A (attention + router) + the LM head
    double expert_load_ms()       const { return expert_load_ms_; }
    double expert_compute_ms()    const { return expert_compute_ms_; }
    double nonexpert_compute_ms() const { return nonexpert_compute_ms_; }

private:
    const ModelManifest*   manifest_ = nullptr;
    const ResidentWeights* resident_ = nullptr;
    KVCacheManager*        kv_       = nullptr;
    ggml_backend_t         backend_  = nullptr;
    ggml_gallocr_t         galloc_   = nullptr;
    ExpertStore            experts_;

    ggml_context*         hidden_ctx_ = nullptr;
    ggml_backend_buffer_t hidden_buf_ = nullptr;
    ggml_tensor*          hidden_     = nullptr;  // [n_embd, max_tokens] f32

    int max_tokens_ = 0;
    int n_threads_  = 4;

    double expert_load_ms_       = 0.0;
    double expert_compute_ms_    = 0.0;
    double nonexpert_compute_ms_ = 0.0;

    // Look up a resident weight by per-layer suffix (e.g. "attn_q.weight").
    ggml_tensor* w(int layer, const char* suffix) const;
};

}  // namespace edgemoe
