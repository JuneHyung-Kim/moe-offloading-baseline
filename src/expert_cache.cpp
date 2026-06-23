#include "edgemoe/expert_cache.h"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace edgemoe {

bool ExpertCache::init(const ModelManifest& manifest, ggml_backend_buffer_type_t buft,
                       int capacity) {
    const ModelConfig& cfg = manifest.config();
    n_layers_ = cfg.n_layers;
    n_expert_ = cfg.n_expert;

    if (capacity <= 0) {  // disabled: engine keeps the streaming path
        capacity_ = 0;
        return true;
    }
    if (capacity < n_expert_) {
        std::fprintf(stderr,
            "ERROR: --cache-experts %d below floor %d: a single layer step may select up "
            "to n_expert distinct experts, which must be co-resident for one mul_mat_id\n",
            capacity, n_expert_);
        return false;
    }
    capacity_ = capacity;

    // All layers share the expert tensor shape and quant type; take them from
    // layer 0. Per-expert file offsets differ per layer and are passed in later.
    const TensorMeta* gm = manifest.get("blk.0.ffn_gate_exps.weight");
    const TensorMeta* um = manifest.get("blk.0.ffn_up_exps.weight");
    const TensorMeta* dm = manifest.get("blk.0.ffn_down_exps.weight");
    if (!gm || !um || !dm) {
        std::fprintf(stderr, "ERROR: ExpertCache: missing expert stacks for layer 0\n");
        return false;
    }
    gate_stride_ = gm->expert_stride;
    up_stride_   = um->expert_stride;
    down_stride_ = dm->expert_stride;

    const int n_embd   = cfg.n_embd;
    const int n_ff_exp = cfg.n_ff_exp;

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 3 + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) {
        std::fprintf(stderr, "ERROR: ExpertCache: ggml_init failed\n");
        return false;
    }
    gate_ = ggml_new_tensor_3d(ctx_, gm->type, n_embd, n_ff_exp, capacity_);
    up_   = ggml_new_tensor_3d(ctx_, um->type, n_embd, n_ff_exp, capacity_);
    down_ = ggml_new_tensor_3d(ctx_, dm->type, n_ff_exp, n_embd, capacity_);
    ggml_set_name(gate_, "expert_cache_gate");
    ggml_set_name(up_,   "expert_cache_up");
    ggml_set_name(down_, "expert_cache_down");
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buf_) {
        std::fprintf(stderr, "ERROR: ExpertCache: buffer alloc failed (capacity %d)\n", capacity_);
        destroy();
        return false;
    }

    // Slot offset c*stride must equal mul_mat_id's row indexing into the stack, i.e.
    // the per-expert file slice must match the cache tensor's expert stride.
    if (gate_->nb[2] != gate_stride_ || up_->nb[2] != up_stride_ ||
        down_->nb[2] != down_stride_) {
        std::fprintf(stderr,
            "ERROR: ExpertCache: stride mismatch (file %zu/%zu/%zu vs tensor %zu/%zu/%zu)\n",
            gate_stride_, up_stride_, down_stride_,
            (size_t)gate_->nb[2], (size_t)up_->nb[2], (size_t)down_->nb[2]);
        destroy();
        return false;
    }

    slot_of_.assign((size_t)n_layers_ * n_expert_, -1);
    meta_.assign(capacity_, SlotMeta{});
    free_slots_.resize(capacity_);
    for (int i = 0; i < capacity_; ++i) free_slots_[i] = capacity_ - 1 - i;  // hand out low slots first
    H_.assign((size_t)n_layers_ * n_expert_, 0);
    pinned_.assign(capacity_, 0);
    pinned_list_.clear();
    used_last_.clear();
    used_cur_.clear();
    T_ = 0.0;
    cache_bytes_ = (size_t)capacity_ * (gate_stride_ + up_stride_ + down_stride_);
    return true;
}

void ExpertCache::destroy() {
    if (buf_) { ggml_backend_buffer_free(buf_); buf_ = nullptr; }
    if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
    gate_ = up_ = down_ = nullptr;
    capacity_ = 0;
}

void ExpertCache::begin_sequence() {
    std::fill(H_.begin(), H_.end(), 0);
    used_last_.clear();
    used_cur_.clear();
    T_ = 0.0;
}

void ExpertCache::begin_forward_pass(int n_tokens) { T_ += (double)n_tokens; }

void ExpertCache::end_forward_pass() {
    used_last_ = std::move(used_cur_);
    used_cur_.clear();
}

void ExpertCache::begin_layer_step() {
    for (int s : pinned_list_) pinned_[s] = 0;
    pinned_list_.clear();
}

void ExpertCache::pin(int slot) {
    if (!pinned_[slot]) {
        pinned_[slot] = 1;
        pinned_list_.push_back(slot);
    }
}

int ExpertCache::pick_victim(int cur_layer) const {
    // Eq. 4 priority p_t; evict the lowest. Single precision => C_t = H_t.
    //   p_t = H_t / T            (+ 1/D_t if used in the previous forward pass)
    //   D_t = (l_t - l_i + l_n) % l_n + 0.1
    const double T = T_ > 0.0 ? T_ : 1.0;
    double best = std::numeric_limits<double>::infinity();
    int    victim = -1;
    for (int s = 0; s < capacity_; ++s) {
        const SlotMeta& m = meta_[s];
        if (!m.valid || pinned_[s]) continue;
        const int idx = m.layer * n_expert_ + m.expert;
        double p = (double)H_[idx] / T;
        if (used_last_.count(idx)) {
            const int d = (m.layer - cur_layer + n_layers_) % n_layers_;
            p += 1.0 / ((double)d + 0.1);
        }
        if (p < best) { best = p; victim = s; }
    }
    return victim;
}

bool ExpertCache::load_slot(int slot, int expert, ExpertStore& store, const TensorMeta& gate_m,
                            const TensorMeta& up_m, const TensorMeta& down_m) {
    const std::vector<int> one = {expert};
    auto fill = [&](const TensorMeta& m, ggml_tensor* dst, size_t stride) -> bool {
        if (staging_.size() < stride) staging_.resize(stride);
        if (!store.load_slices(m, one, staging_.data())) return false;
        ggml_backend_tensor_set(dst, staging_.data(), (size_t)slot * stride, stride);
        return true;
    };
    return fill(gate_m, gate_, gate_stride_)
        && fill(up_m,   up_,   up_stride_)
        && fill(down_m, down_, down_stride_);
}

int ExpertCache::ensure_resident(int layer, int expert, ExpertStore& store,
                                 const TensorMeta& gate_m, const TensorMeta& up_m,
                                 const TensorMeta& down_m, bool& was_miss) {
    const int idx = layer * n_expert_ + expert;
    int slot = slot_of_[idx];
    if (slot >= 0) {  // hit
        was_miss = false;
        ++hits_;
        pin(slot);
        return slot;
    }

    was_miss = true;
    ++misses_;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        slot = pick_victim(layer);
        if (slot < 0) {
            std::fprintf(stderr,
                "ERROR: ExpertCache: no evictable slot (capacity %d, all pinned)\n", capacity_);
            return -1;
        }
        const SlotMeta& vm = meta_[slot];
        slot_of_[vm.layer * n_expert_ + vm.expert] = -1;
    }

    if (!load_slot(slot, expert, store, gate_m, up_m, down_m)) return -1;
    meta_[slot] = SlotMeta{layer, expert, true};
    slot_of_[idx] = slot;
    pin(slot);
    return slot;
}

void ExpertCache::record_use(int layer, const std::vector<int32_t>& selected) {
    for (int32_t e : selected) {
        const int idx = layer * n_expert_ + e;
        ++H_[idx];
        used_cur_.insert(idx);
    }
}

}  // namespace edgemoe
