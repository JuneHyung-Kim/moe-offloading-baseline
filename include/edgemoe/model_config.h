#pragma once

#include <string>

#include "ggml.h"

namespace edgemoe {

// Hyperparameters of an MoE decoder model, extracted from GGUF KV metadata.
// Only fields the engine actually uses are kept; there is no dense-FFN field
// because the target models route every FFN token through experts.
struct ModelConfig {
    std::string arch_name;
    std::string model_name;

    int n_layers   = 0;
    int n_embd     = 0;   // hidden / embedding dimension
    int n_heads    = 0;   // query heads
    int n_kv_heads = 0;   // key/value heads (GQA)
    int head_dim   = 0;   // per-head dimension

    int n_expert      = 0;  // total routed experts per layer
    int n_expert_used = 0;  // experts activated per token (top-k)
    int n_ff_exp      = 0;  // per-expert FFN intermediate dimension

    int   vocab_size  = 0;
    int   max_seq_len = 2048;
    float rope_theta  = 1000000.0f;
    float rms_norm_eps = 1e-6f;

    // Normalize the top-k router weights so they sum to 1 per token.
    bool expert_weights_norm = true;

    // Dominant quantization type of the large weight tensors.
    ggml_type weight_type = GGML_TYPE_F32;

    void print() const;
};

}  // namespace edgemoe
