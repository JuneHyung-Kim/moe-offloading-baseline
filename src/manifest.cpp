#include "edgemoe/manifest.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <vector>

#include "gguf.h"

namespace edgemoe {

// --- typed GGUF KV getters (return fallback if missing or wrong type) ---

static uint32_t kv_u32(gguf_context* ctx, const std::string& key, uint32_t fallback = 0) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_UINT32) return fallback;
    return gguf_get_val_u32(ctx, id);
}

static float kv_f32(gguf_context* ctx, const std::string& key, float fallback = 0.0f) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_FLOAT32) return fallback;
    return gguf_get_val_f32(ctx, id);
}

static bool kv_bool(gguf_context* ctx, const std::string& key, bool fallback) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_BOOL) return fallback;
    return gguf_get_val_bool(ctx, id);
}

static std::string kv_str(gguf_context* ctx, const std::string& key, const char* fallback = "") {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) return fallback;
    return gguf_get_val_str(ctx, id);
}

bool ModelManifest::load(const std::string& path) {
    ggml_context* meta_ctx = nullptr;
    gguf_init_params params = {};
    params.no_alloc = true;        // header + metadata only, no tensor data
    params.ctx = &meta_ctx;

    gguf_context* gguf = gguf_init_from_file(path.c_str(), params);
    if (!gguf) {
        std::fprintf(stderr, "ERROR: failed to open GGUF file: %s\n", path.c_str());
        return false;
    }

    std::string arch = kv_str(gguf, "general.architecture");
    if (arch.empty()) {
        std::fprintf(stderr, "ERROR: missing general.architecture: %s\n", path.c_str());
        gguf_free(gguf);
        ggml_free(meta_ctx);
        return false;
    }
    config_.arch_name  = arch;
    config_.model_name = kv_str(gguf, "general.name", "unknown");

    config_.n_layers   = (int)kv_u32(gguf, arch + ".block_count");
    config_.n_embd     = (int)kv_u32(gguf, arch + ".embedding_length");
    config_.n_heads    = (int)kv_u32(gguf, arch + ".attention.head_count");
    config_.n_kv_heads = (int)kv_u32(gguf, arch + ".attention.head_count_kv");
    config_.vocab_size = (int)kv_u32(gguf, arch + ".vocab_size");
    config_.max_seq_len = (int)kv_u32(gguf, arch + ".context_length", 2048);

    config_.rope_theta   = kv_f32(gguf, arch + ".rope.freq_base", 1000000.0f);
    config_.rms_norm_eps = kv_f32(gguf, arch + ".attention.layer_norm_rms_epsilon", 1e-6f);

    // head_dim: prefer explicit attention.key_length, else hidden / n_heads.
    int explicit_head_dim = (int)kv_u32(gguf, arch + ".attention.key_length");
    config_.head_dim = explicit_head_dim > 0 ? explicit_head_dim
                     : (config_.n_heads > 0 ? config_.n_embd / config_.n_heads : 0);

    // MoE parameters. A model without experts is out of scope — fail loudly.
    config_.n_expert      = (int)kv_u32(gguf, arch + ".expert_count");
    config_.n_expert_used = (int)kv_u32(gguf, arch + ".expert_used_count");
    config_.n_ff_exp      = (int)kv_u32(gguf, arch + ".expert_feed_forward_length");
    config_.expert_weights_norm = kv_bool(gguf, arch + ".expert_weights_norm", true);

    if (config_.n_expert <= 0 || config_.n_expert_used <= 0 || config_.n_ff_exp <= 0) {
        std::fprintf(stderr,
            "ERROR: '%s' is not an MoE model (expert_count=%d used=%d ff_exp=%d)\n",
            arch.c_str(), config_.n_expert, config_.n_expert_used, config_.n_ff_exp);
        gguf_free(gguf);
        ggml_free(meta_ctx);
        return false;
    }

    // Tensor metadata.
    size_t  data_offset = gguf_get_data_offset(gguf);
    int64_t n_tensors   = gguf_get_n_tensors(gguf);

    for (int64_t i = 0; i < n_tensors; i++) {
        TensorMeta m;
        m.name        = gguf_get_tensor_name(gguf, i);
        m.type        = gguf_get_tensor_type(gguf, i);
        m.file_offset = data_offset + gguf_get_tensor_offset(gguf, i);
        m.byte_size   = gguf_get_tensor_size(gguf, i);

        if (ggml_tensor* t = ggml_get_tensor(meta_ctx, m.name.c_str())) {
            m.n_dims = ggml_n_dims(t);
            for (int d = 0; d < 4; d++) m.ne[d] = t->ne[d];
        }

        // Expert stacks are the only 3D tensors whose outermost dimension is the
        // expert count. Detecting by structure (not by name suffix) avoids
        // misclassifying 1D per-expert tensors such as `ffn_norm_exps.weight`,
        // which also ends in "_exps.weight" but is a norm scale, not a weight
        // stack to offload.
        if (m.n_dims == 3 && m.ne[2] == (int64_t)config_.n_expert) {
            m.is_expert = true;
            m.expert_stride = m.byte_size / (size_t)config_.n_expert;
        }

        // First large tensor sets the dominant weight type.
        if (m.byte_size > 1024 * 1024 && config_.weight_type == GGML_TYPE_F32) {
            config_.weight_type = m.type;
        }

        tensors_[m.name] = std::move(m);
    }

    if (config_.vocab_size == 0) {
        auto it = tensors_.find("token_embd.weight");
        if (it != tensors_.end()) config_.vocab_size = (int)it->second.ne[1];
    }

    gguf_free(gguf);
    ggml_free(meta_ctx);
    return true;
}

const TensorMeta* ModelManifest::get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? &it->second : nullptr;
}

void ModelManifest::print_summary() const {
    std::fprintf(stderr, "\n=== Model Manifest ===\n");
    config_.print();
    std::fprintf(stderr, "\nTensors: %zu\n", tensors_.size());

    std::vector<const TensorMeta*> sorted;
    sorted.reserve(tensors_.size());
    for (auto& kv : tensors_) sorted.push_back(&kv.second);
    std::sort(sorted.begin(), sorted.end(),
              [](auto a, auto b) { return a->file_offset < b->file_offset; });

    for (auto* m : sorted) {
        std::fprintf(stderr, "  %-32s %-6s [", m->name.c_str(), ggml_type_name(m->type));
        for (int d = 0; d < m->n_dims; d++) {
            std::fprintf(stderr, d ? ",%" PRId64 : "%" PRId64, m->ne[d]);
        }
        std::fprintf(stderr, "] off=%zu size=%zuB", m->file_offset, m->byte_size);
        if (m->is_expert) std::fprintf(stderr, " expert_stride=%zuB", m->expert_stride);
        std::fprintf(stderr, "\n");
    }
}

}  // namespace edgemoe
