#include "edgemoe/model_config.h"

#include <cstdio>

namespace edgemoe {

void ModelConfig::print() const {
    std::fprintf(stderr,
        "ModelConfig{arch=%s name=%s\n"
        "  n_layers=%d n_embd=%d n_heads=%d n_kv_heads=%d head_dim=%d\n"
        "  n_expert=%d n_expert_used=%d n_ff_exp=%d\n"
        "  vocab_size=%d max_seq_len=%d rope_theta=%.1f rms_norm_eps=%.1e\n"
        "  expert_weights_norm=%d weight_type=%s}\n",
        arch_name.c_str(), model_name.c_str(),
        n_layers, n_embd, n_heads, n_kv_heads, head_dim,
        n_expert, n_expert_used, n_ff_exp,
        vocab_size, max_seq_len, rope_theta, rms_norm_eps,
        (int)expert_weights_norm, ggml_type_name(weight_type));
}

}  // namespace edgemoe
