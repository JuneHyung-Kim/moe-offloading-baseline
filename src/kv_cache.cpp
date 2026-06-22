#include "edgemoe/kv_cache.h"

#include <cstdio>

#include "ggml-alloc.h"

namespace edgemoe {

bool KVCacheManager::init(const ModelConfig& cfg, int max_seq_len,
                          ggml_backend_buffer_type_t buft) {
    if (cfg.n_layers <= 0 || cfg.n_kv_heads <= 0 || cfg.head_dim <= 0 || max_seq_len <= 0) {
        std::fprintf(stderr,
            "ERROR: KVCacheManager invalid params (layers=%d kvh=%d hd=%d max_seq=%d)\n",
            cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, max_seq_len);
        return false;
    }

    max_seq_len_ = max_seq_len;
    seq_len_     = 0;

    const int n_layers    = cfg.n_layers;
    const int n_embd_gqa  = cfg.n_kv_heads * cfg.head_dim;

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 2 * n_layers + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) {
        std::fprintf(stderr, "ERROR: KVCacheManager ggml_init failed\n");
        return false;
    }

    k_tensors_.resize(n_layers);
    v_tensors_.resize(n_layers);
    for (int l = 0; l < n_layers; l++) {
        k_tensors_[l] = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, n_embd_gqa, max_seq_len);
        v_tensors_[l] = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, n_embd_gqa, max_seq_len);
        ggml_format_name(k_tensors_[l], "cache_k_l%d", l);
        ggml_format_name(v_tensors_[l], "cache_v_l%d", l);
    }

    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buf_) {
        std::fprintf(stderr, "ERROR: failed to allocate KV cache buffer\n");
        destroy();
        return false;
    }
    ggml_backend_buffer_clear(buf_, 0);
    total_bytes_ = ggml_backend_buffer_get_size(buf_);
    return true;
}

void KVCacheManager::destroy() {
    if (buf_) { ggml_backend_buffer_free(buf_); buf_ = nullptr; }
    if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
    k_tensors_.clear();
    v_tensors_.clear();
    seq_len_     = 0;
    total_bytes_ = 0;
}

}  // namespace edgemoe
