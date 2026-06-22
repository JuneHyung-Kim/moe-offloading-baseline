#pragma once

#include <cstddef>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "edgemoe/model_config.h"

namespace edgemoe {

// Per-layer FP16 key/value cache. Every layer is uniform GQA: K and V are each
// [n_kv_heads * head_dim, max_seq_len], allocated once in a single backend
// buffer. (The target models use uniform attention; sliding-window / per-layer
// variation is out of scope until a model needs it.)
class KVCacheManager {
public:
    KVCacheManager() = default;
    ~KVCacheManager() { destroy(); }

    KVCacheManager(const KVCacheManager&) = delete;
    KVCacheManager& operator=(const KVCacheManager&) = delete;

    bool init(const ModelConfig& cfg, int max_seq_len, ggml_backend_buffer_type_t buft);
    void destroy();

    ggml_tensor* k(int layer) const { return k_tensors_[layer]; }
    ggml_tensor* v(int layer) const { return v_tensors_[layer]; }

    int  seq_len() const       { return seq_len_; }
    void set_seq_len(int len)  { seq_len_ = len; }
    void advance(int n = 1)    { seq_len_ += n; }
    int  max_seq_len() const   { return max_seq_len_; }

    size_t total_bytes() const { return total_bytes_; }

private:
    std::vector<ggml_tensor*> k_tensors_;
    std::vector<ggml_tensor*> v_tensors_;
    ggml_context*             ctx_ = nullptr;
    ggml_backend_buffer_t     buf_ = nullptr;

    int    seq_len_     = 0;
    int    max_seq_len_ = 0;
    size_t total_bytes_ = 0;
};

}  // namespace edgemoe
