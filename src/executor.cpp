#include "edgemoe/executor.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "ggml-cpu.h"

namespace edgemoe {

namespace {
using time_point = std::chrono::steady_clock::time_point;
inline time_point now() { return std::chrono::steady_clock::now(); }
inline double ms_since(time_point t0) {
    return std::chrono::duration<double, std::milli>(now() - t0).count();
}
}  // namespace

bool BlockExecutor::init(const ModelManifest& manifest, const ResidentWeights& resident,
                         KVCacheManager& kv, const std::string& gguf_path,
                         ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                         int max_tokens, int n_threads, int cache_experts) {
    manifest_   = &manifest;
    resident_   = &resident;
    kv_         = &kv;
    backend_    = backend;
    max_tokens_ = max_tokens;
    n_threads_  = n_threads;

    if (!experts_.open(gguf_path)) return false;
    if (!cache_.init(manifest, buft, cache_experts)) return false;

    galloc_ = ggml_gallocr_new(buft);
    if (!galloc_) {
        std::fprintf(stderr, "ERROR: BlockExecutor gallocr alloc failed\n");
        return false;
    }

    // Persistent FP32 hidden state, reused across layers and graph stages.
    const int n_embd = manifest.config().n_embd;
    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() + 64;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    hidden_ctx_ = ggml_init(ip);
    hidden_ = ggml_new_tensor_2d(hidden_ctx_, GGML_TYPE_F32, n_embd, max_tokens);
    ggml_set_name(hidden_, "hidden_state");
    hidden_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(hidden_ctx_, buft);
    if (!hidden_buf_) {
        std::fprintf(stderr, "ERROR: BlockExecutor hidden buffer alloc failed\n");
        destroy();
        return false;
    }

    if (ggml_backend_is_cpu(backend_)) {
        ggml_backend_cpu_set_n_threads(backend_, n_threads_);
    }
    return true;
}

void BlockExecutor::destroy() {
    experts_.close();
    cache_.destroy();
    if (galloc_)     { ggml_gallocr_free(galloc_); galloc_ = nullptr; }
    if (hidden_buf_) { ggml_backend_buffer_free(hidden_buf_); hidden_buf_ = nullptr; }
    if (hidden_ctx_) { ggml_free(hidden_ctx_); hidden_ctx_ = nullptr; }
    hidden_ = nullptr;
}

ggml_tensor* BlockExecutor::w(int layer, const char* suffix) const {
    std::string name = "blk." + std::to_string(layer) + "." + suffix;
    ggml_tensor* t = resident_->get(name);
    if (!t) std::fprintf(stderr, "ERROR: missing resident weight %s\n", name.c_str());
    return t;
}

void BlockExecutor::set_hidden(const float* data, int n_tokens) {
    const int n_embd = manifest_->config().n_embd;
    ggml_backend_tensor_set(hidden_, data, 0, (size_t)n_embd * n_tokens * sizeof(float));
}

void BlockExecutor::get_hidden(float* out, int n_tokens) const {
    const int n_embd = manifest_->config().n_embd;
    ggml_backend_tensor_get(hidden_, out, 0, (size_t)n_embd * n_tokens * sizeof(float));
}

bool BlockExecutor::run_attn_router(int layer, int n_tokens, int start_pos,
                                    AttnRouterResult& out) {
    const ModelConfig& cfg = manifest_->config();
    const int n_embd     = cfg.n_embd;
    const int n_head     = cfg.n_heads;
    const int n_kv_head  = cfg.n_kv_heads;
    const int head_dim   = cfg.head_dim;
    const int n_embd_gqa = n_kv_head * head_dim;   // K/V width
    const int attn_dim   = n_head * head_dim;      // attention output width (pre-Wo)
    const int n_expert   = cfg.n_expert;
    const int k          = cfg.n_expert_used;
    const int seq        = start_pos + n_tokens;   // live KV length
    const float scale    = 1.0f / std::sqrt((float)head_dim);

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    // Current tokens' slice of the persistent hidden.
    ggml_tensor* inp = ggml_view_2d(ctx, hidden_, n_embd, n_tokens, hidden_->nb[1], 0);

    // ---- attention ----
    ggml_tensor* normed = ggml_mul(ctx,
        ggml_rms_norm(ctx, inp, cfg.rms_norm_eps), w(layer, "attn_norm.weight"));

    ggml_tensor* Q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w(layer, "attn_q.weight"), normed),
                                     head_dim, n_head, n_tokens);
    ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w(layer, "attn_k.weight"), normed),
                                     head_dim, n_kv_head, n_tokens);
    ggml_tensor* V = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w(layer, "attn_v.weight"), normed),
                                     head_dim, n_kv_head, n_tokens);

    // Qwen3 per-head RMSNorm on Q and K (over head_dim), then RoPE.
    Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, cfg.rms_norm_eps), w(layer, "attn_q_norm.weight"));
    K = ggml_mul(ctx, ggml_rms_norm(ctx, K, cfg.rms_norm_eps), w(layer, "attn_k_norm.weight"));

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(pos);
    Q = ggml_rope_ext(ctx, Q, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                      cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    K = ggml_rope_ext(ctx, K, pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                      cfg.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // Write current K/V into the cache (FP32 -> FP16 via ggml_cpy).
    const size_t kv_stride = (size_t)n_embd_gqa * sizeof(ggml_fp16_t);
    const size_t kv_offset = (size_t)start_pos * kv_stride;
    ggml_tensor* K_flat = ggml_reshape_2d(ctx, K, n_embd_gqa, n_tokens);
    ggml_tensor* V_flat = ggml_reshape_2d(ctx, V, n_embd_gqa, n_tokens);
    ggml_tensor* k_dst = ggml_view_2d(ctx, kv_->k(layer), n_embd_gqa, n_tokens, kv_stride, kv_offset);
    ggml_tensor* v_dst = ggml_view_2d(ctx, kv_->v(layer), n_embd_gqa, n_tokens, kv_stride, kv_offset);
    ggml_tensor* k_store = ggml_cpy(ctx, K_flat, k_dst);
    ggml_tensor* v_store = ggml_cpy(ctx, V_flat, v_dst);

    // Read the live K/V prefix back from the cache.
    ggml_tensor* Kc = ggml_view_2d(ctx, kv_->k(layer), n_embd_gqa, seq, kv_stride, 0);
    Kc = ggml_reshape_3d(ctx, Kc, head_dim, n_kv_head, seq);
    Kc = ggml_cont(ctx, ggml_permute(ctx, Kc, 0, 2, 1, 3));   // [head_dim, seq, n_kv_head]

    ggml_tensor* Qp = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));  // [head_dim, n_tokens, n_head]

    // scores: [seq, n_tokens, n_head] (GQA broadcast n_kv_head -> n_head)
    ggml_tensor* kq = ggml_mul_mat(ctx, Kc, Qp);

    ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq, n_tokens);
    ggml_set_input(mask);
    kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);

    ggml_tensor* Vc = ggml_view_2d(ctx, kv_->v(layer), n_embd_gqa, seq, kv_stride, 0);
    Vc = ggml_reshape_3d(ctx, Vc, head_dim, n_kv_head, seq);
    Vc = ggml_cont(ctx, ggml_permute(ctx, Vc, 1, 2, 0, 3));   // [seq, head_dim, n_kv_head]

    ggml_tensor* kqv = ggml_mul_mat(ctx, Vc, kq);             // [head_dim, n_tokens, n_head]
    kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);                 // [head_dim, n_head, n_tokens]
    ggml_tensor* attn = ggml_cont_2d(ctx, kqv, attn_dim, n_tokens);

    ggml_tensor* attn_out = ggml_mul_mat(ctx, w(layer, "attn_output.weight"), attn);
    ggml_tensor* sa_out   = ggml_add(ctx, attn_out, inp);     // residual

    // Write the post-attention residual back into the persistent hidden.
    ggml_tensor* hidden_dst = ggml_view_2d(ctx, hidden_, n_embd, n_tokens, hidden_->nb[1], 0);
    ggml_tensor* writeback  = ggml_cpy(ctx, sa_out, hidden_dst);

    // ---- router ----
    ggml_tensor* ffn_normed = ggml_mul(ctx,
        ggml_rms_norm(ctx, sa_out, cfg.rms_norm_eps), w(layer, "ffn_norm.weight"));
    ggml_tensor* logits   = ggml_mul_mat(ctx, w(layer, "ffn_gate_inp.weight"), ffn_normed);  // [n_expert, n_tokens]
    ggml_tensor* probs    = ggml_soft_max(ctx, logits);
    ggml_tensor* selected = ggml_top_k(ctx, probs, k);        // [k, n_tokens] I32
    ggml_set_output(probs);
    ggml_set_output(selected);

    // Build graph. KV-store cpys are expanded first so they run before the cache
    // reads (graph_compute executes in node order; the reads are not data
    // dependents of the writes, only the writeback/router are).
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, k_store);
    ggml_build_forward_expand(gf, v_store);
    ggml_build_forward_expand(gf, writeback);
    ggml_build_forward_expand(gf, selected);
    ggml_build_forward_expand(gf, probs);

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        std::fprintf(stderr, "ERROR: gallocr_alloc_graph failed\n");
        ggml_free(ctx);
        return false;
    }

    // Set RoPE positions and the causal mask.
    std::vector<int32_t> pos_data(n_tokens);
    for (int i = 0; i < n_tokens; i++) pos_data[i] = start_pos + i;
    ggml_backend_tensor_set(pos, pos_data.data(), 0, (size_t)n_tokens * sizeof(int32_t));

    std::vector<float> mask_data((size_t)seq * n_tokens);
    for (int i = 0; i < n_tokens; i++) {
        const int q_abs = start_pos + i;
        for (int j = 0; j < seq; j++) {
            mask_data[(size_t)i * seq + j] = (j <= q_abs) ? 0.0f : -INFINITY;
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(float));

    time_point t_attn = now();
    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ERROR: graph_compute failed\n");
        ggml_free(ctx);
        return false;
    }
    nonexpert_compute_ms_ += ms_since(t_attn);

    // Read router outputs and gather per-token combine weights on the host.
    std::vector<int32_t> sel((size_t)k * n_tokens);
    std::vector<float>   prob((size_t)n_expert * n_tokens);
    ggml_backend_tensor_get(selected, sel.data(), 0, sel.size() * sizeof(int32_t));
    ggml_backend_tensor_get(probs, prob.data(), 0, prob.size() * sizeof(float));

    out.n_tokens = n_tokens;
    out.k = k;
    out.selected = sel;
    out.weights.assign((size_t)k * n_tokens, 0.0f);
    for (int i = 0; i < n_tokens; i++) {
        float sum = 0.0f;
        for (int j = 0; j < k; j++) {
            int e = sel[(size_t)i * k + j];
            float wgt = prob[(size_t)i * n_expert + e];
            out.weights[(size_t)i * k + j] = wgt;
            sum += wgt;
        }
        if (cfg.expert_weights_norm && sum > 0.0f) {
            for (int j = 0; j < k; j++) out.weights[(size_t)i * k + j] /= sum;
        }
    }

    ggml_free(ctx);
    return true;
}

bool BlockExecutor::embed(const int32_t* tokens, int n_tokens) {
    const int n_embd = manifest_->config().n_embd;
    ggml_tensor* tok_embd = resident_->get("token_embd.weight");
    if (!tok_embd) {
        std::fprintf(stderr, "ERROR: token_embd.weight not resident\n");
        return false;
    }

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(ids);
    ggml_tensor* rows = ggml_get_rows(ctx, tok_embd, ids);  // [n_embd, n_tokens] f32
    ggml_tensor* dst = ggml_view_2d(ctx, hidden_, n_embd, n_tokens, hidden_->nb[1], 0);
    ggml_tensor* cpy = ggml_cpy(ctx, rows, dst);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(ids, tokens, 0, (size_t)n_tokens * sizeof(int32_t));
    bool ok = ggml_backend_graph_compute(backend_, gf) == GGML_STATUS_SUCCESS;
    ggml_free(ctx);
    return ok;
}

bool BlockExecutor::forward(const int32_t* tokens, int n_tokens, int start_pos) {
    if (!embed(tokens, n_tokens)) return false;
    if (cache_.enabled()) cache_.begin_forward_pass(n_tokens);
    const int n_layers = manifest_->config().n_layers;
    for (int l = 0; l < n_layers; l++) {
        AttnRouterResult r;
        if (!run_attn_router(l, n_tokens, start_pos, r)) return false;
        if (!run_experts(l, r)) return false;
    }
    if (cache_.enabled()) cache_.end_forward_pass();
    return true;
}

bool BlockExecutor::compute_logits(float* out, int token_pos) {
    const ModelConfig& cfg = manifest_->config();
    const int n_embd = cfg.n_embd;
    ggml_tensor* out_norm = resident_->get("output_norm.weight");
    ggml_tensor* lm_head  = resident_->get("output.weight");
    if (!out_norm || !lm_head) {
        std::fprintf(stderr, "ERROR: output_norm/output weights not resident\n");
        return false;
    }

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* h = ggml_view_2d(ctx, hidden_, n_embd, 1, hidden_->nb[1],
                                  (size_t)token_pos * hidden_->nb[1]);
    ggml_tensor* normed = ggml_mul(ctx, ggml_rms_norm(ctx, h, cfg.rms_norm_eps), out_norm);
    ggml_tensor* logits = ggml_mul_mat(ctx, lm_head, normed);  // [vocab, 1]
    ggml_set_output(logits);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) { ggml_free(ctx); return false; }
    time_point t_head = now();
    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    nonexpert_compute_ms_ += ms_since(t_head);
    ggml_backend_tensor_get(logits, out, 0, (size_t)cfg.vocab_size * sizeof(float));
    ggml_free(ctx);
    return true;
}

ggml_tensor* BlockExecutor::build_expert_ffn(ggml_context* ctx, ggml_tensor* gate_stack,
                                             ggml_tensor* up_stack, ggml_tensor* down_stack,
                                             ggml_tensor* ids, ggml_tensor* wts, int layer,
                                             int n_tokens, int k) {
    const ModelConfig& cfg = manifest_->config();
    const int n_embd = cfg.n_embd;

    ggml_tensor* inp = ggml_view_2d(ctx, hidden_, n_embd, n_tokens, hidden_->nb[1], 0);
    ggml_tensor* ffn_normed = ggml_mul(ctx,
        ggml_rms_norm(ctx, inp, cfg.rms_norm_eps), w(layer, "ffn_norm.weight"));
    ggml_tensor* b = ggml_reshape_3d(ctx, ffn_normed, n_embd, 1, n_tokens);

    // SwiGLU expert FFN over only the selected experts (rows picked by `ids`).
    ggml_tensor* gate = ggml_mul_mat_id(ctx, gate_stack, b, ids);   // [n_ff_exp, k, n_tokens]
    ggml_tensor* up   = ggml_mul_mat_id(ctx, up_stack, b, ids);
    ggml_tensor* act  = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    ggml_tensor* exp_out = ggml_mul_mat_id(ctx, down_stack, act, ids);  // [n_embd, k, n_tokens]

    // Weight each expert's output, then sum across the k selected experts.
    exp_out = ggml_mul(ctx, exp_out, wts);
    ggml_tensor* moe = ggml_view_2d(ctx, exp_out, n_embd, n_tokens, exp_out->nb[2], 0);
    for (int j = 1; j < k; j++) {
        ggml_tensor* slot = ggml_view_2d(ctx, exp_out, n_embd, n_tokens,
                                         exp_out->nb[2], (size_t)j * exp_out->nb[1]);
        moe = ggml_add(ctx, moe, slot);
    }

    ggml_tensor* out = ggml_add(ctx, moe, inp);   // residual
    ggml_tensor* hidden_dst = ggml_view_2d(ctx, hidden_, n_embd, n_tokens, hidden_->nb[1], 0);
    return ggml_cpy(ctx, out, hidden_dst);
}

bool BlockExecutor::run_experts(int layer, const AttnRouterResult& sel) {
    if (cache_.enabled()) return run_experts_cached(layer, sel);

    const ModelConfig& cfg = manifest_->config();
    const int n_embd    = cfg.n_embd;
    const int n_ff_exp  = cfg.n_ff_exp;
    const int n_tokens  = sel.n_tokens;
    const int k         = sel.k;

    const TensorMeta* gate_m = manifest_->get("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
    const TensorMeta* up_m   = manifest_->get("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
    const TensorMeta* down_m = manifest_->get("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
    if (!gate_m || !up_m || !down_m) {
        std::fprintf(stderr, "ERROR: missing expert stacks for layer %d\n", layer);
        return false;
    }

    // Distinct experts to load, plus the per-slot remap into the compacted set.
    ExpertSelection cs = compact_experts(sel.selected);
    const int n_unique = (int)cs.unique.size();

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * (64 + 4 * k) + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    // Compacted expert stacks (filled from flash after allocation), the remapped
    // ids, and the combine weights — all graph inputs.
    ggml_tensor* gate_s = ggml_new_tensor_3d(ctx, gate_m->type, n_embd, n_ff_exp, n_unique);
    ggml_tensor* up_s   = ggml_new_tensor_3d(ctx, up_m->type, n_embd, n_ff_exp, n_unique);
    ggml_tensor* down_s = ggml_new_tensor_3d(ctx, down_m->type, n_ff_exp, n_embd, n_unique);
    ggml_tensor* ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens);
    ggml_tensor* wts    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens);
    for (ggml_tensor* t : {gate_s, up_s, down_s, ids, wts}) ggml_set_input(t);

    ggml_tensor* writeback =
        build_expert_ffn(ctx, gate_s, up_s, down_s, ids, wts, layer, n_tokens, k);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, writeback);

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        std::fprintf(stderr, "ERROR: gallocr_alloc_graph (experts) failed\n");
        ggml_free(ctx);
        return false;
    }

    // Load only the selected expert slices from flash into the compacted stacks.
    std::vector<char> buf;
    auto load = [&](ggml_tensor* dst, const TensorMeta* m) -> bool {
        buf.resize((size_t)n_unique * m->expert_stride);
        if (!experts_.load_slices(*m, cs.unique, buf.data())) return false;
        ggml_backend_tensor_set(dst, buf.data(), 0, buf.size());
        return true;
    };
    time_point t_load = now();
    bool loaded = load(gate_s, gate_m) && load(up_s, up_m) && load(down_s, down_m);
    expert_load_ms_ += ms_since(t_load);
    if (!loaded) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(ids, cs.remapped.data(), 0, cs.remapped.size() * sizeof(int32_t));
    ggml_backend_tensor_set(wts, sel.weights.data(), 0, sel.weights.size() * sizeof(float));

    time_point t_exp = now();
    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ERROR: graph_compute (experts) failed\n");
        ggml_free(ctx);
        return false;
    }
    expert_compute_ms_ += ms_since(t_exp);

    ggml_free(ctx);
    return true;
}

bool BlockExecutor::run_experts_cached(int layer, const AttnRouterResult& sel) {
    const int n_tokens = sel.n_tokens;
    const int k        = sel.k;

    const TensorMeta* gate_m = manifest_->get("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
    const TensorMeta* up_m   = manifest_->get("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
    const TensorMeta* down_m = manifest_->get("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
    if (!gate_m || !up_m || !down_m) {
        std::fprintf(stderr, "ERROR: missing expert stacks for layer %d\n", layer);
        return false;
    }

    // Make every distinct selected expert resident; only misses reach flash. Each
    // gets pinned for this step so a later miss cannot evict a co-selected expert.
    ExpertSelection cs = compact_experts(sel.selected);   // reused for the distinct set
    cache_.begin_layer_step();
    time_point t_load = now();
    for (int e : cs.unique) {
        bool was_miss = false;
        if (cache_.ensure_resident(layer, e, experts_, *gate_m, *up_m, *down_m, was_miss) < 0) {
            return false;
        }
    }
    expert_load_ms_ += ms_since(t_load);
    cache_.record_use(layer, sel.selected);

    // ids map each token's selected expert to its global cache slot.
    std::vector<int32_t> ids_data((size_t)k * n_tokens);
    for (size_t i = 0; i < sel.selected.size(); ++i) {
        ids_data[i] = cache_.slot_of(layer, sel.selected[i]);
    }

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * (64 + 4 * k) + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, n_tokens);
    ggml_tensor* wts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, n_tokens);
    ggml_set_input(ids);
    ggml_set_input(wts);

    // The expert stacks are the persistent cache buffers (pre-allocated leaves).
    ggml_tensor* writeback = build_expert_ffn(ctx, cache_.gate(), cache_.up(), cache_.down(),
                                              ids, wts, layer, n_tokens, k);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, writeback);

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        std::fprintf(stderr, "ERROR: gallocr_alloc_graph (cached experts) failed\n");
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(ids, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(wts, sel.weights.data(), 0, sel.weights.size() * sizeof(float));

    time_point t_exp = now();
    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ERROR: graph_compute (cached experts) failed\n");
        ggml_free(ctx);
        return false;
    }
    expert_compute_ms_ += ms_since(t_exp);

    ggml_free(ctx);
    return true;
}

}  // namespace edgemoe
