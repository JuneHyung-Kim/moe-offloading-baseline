#include "edgemoe/session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "ggml-cpu.h"

namespace edgemoe {

namespace {

// Compact per-position record writer for the .logprobs format. `logits` is the
// raw LM-head output for one position; this converts it to logprobs (stable
// log-sum-exp), then writes the target logprob and the top-k (id, logprob)
// pairs sorted by descending logit. `order` is scratch reused across calls.
void write_logprob_record(std::FILE* f, std::vector<float>& logits, int target,
                          int top_k, std::vector<int32_t>& order) {
    const int vocab = (int)logits.size();
    float maxl = logits[0];
    for (float x : logits) maxl = x > maxl ? x : maxl;
    double sum = 0.0;
    for (float x : logits) sum += std::exp((double)(x - maxl));
    const float log_z = maxl + (float)std::log(sum);

    const float target_lp = logits[target] - log_z;
    std::fwrite(&target, sizeof(int32_t), 1, f);
    std::fwrite(&target_lp, sizeof(float), 1, f);

    for (int i = 0; i < vocab; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    for (int j = 0; j < top_k; ++j) {
        int32_t id = order[j];
        std::fwrite(&id, sizeof(int32_t), 1, f);
    }
    for (int j = 0; j < top_k; ++j) {
        float lp = logits[order[j]] - log_z;
        std::fwrite(&lp, sizeof(float), 1, f);
    }
}

}  // namespace

using clock = std::chrono::steady_clock;
static double ms_since(clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

bool InferenceSession::init(const Config& cfg) {
    if (!manifest_.load(cfg.model_path)) return false;
    const ModelConfig& mc = manifest_.config();

    max_seq_len_   = cfg.max_seq_len > 0 ? cfg.max_seq_len : mc.max_seq_len;
    prefill_chunk_ = std::max(1, cfg.prefill_chunk);

    backend_ = ggml_backend_cpu_init();
    if (!backend_) {
        std::fprintf(stderr, "ERROR: failed to init CPU backend\n");
        return false;
    }
    buft_ = ggml_backend_get_default_buffer_type(backend_);

    clock::time_point t0 = clock::now();
    if (!resident_.load(manifest_, cfg.model_path, buft_)) return false;
    telemetry_.resident_load_ms = ms_since(t0);
    telemetry_.resident_bytes   = resident_.total_bytes();

    if (!kv_.init(mc, max_seq_len_, buft_)) return false;
    telemetry_.kv_bytes = kv_.total_bytes();
    if (!executor_.init(manifest_, resident_, kv_, cfg.model_path, backend_, buft_,
                        prefill_chunk_, cfg.n_threads, cfg.cache_experts)) {
        return false;
    }
    executor_.set_cold_reads(cfg.cold_reads);
    telemetry_.cache_bytes = executor_.cache_bytes();
    pos_ = 0;
    return true;
}

void InferenceSession::destroy() {
    executor_.destroy();
    kv_.destroy();
    resident_.destroy();
    if (backend_) { ggml_backend_free(backend_); backend_ = nullptr; }
    pos_ = 0;
}

bool InferenceSession::prefill(const std::vector<int>& tokens, std::vector<float>& logits_out) {
    const int vocab = manifest_.config().vocab_size;
    logits_out.resize(vocab);

    // Process the prompt in chunks bounded by the hidden-buffer width. Only the
    // final chunk's last position is needed for the next-token logits.
    std::vector<int32_t> chunk;
    size_t i = 0;
    while (i < tokens.size()) {
        int n = (int)std::min((size_t)prefill_chunk_, tokens.size() - i);
        if (pos_ + n > max_seq_len_) {
            std::fprintf(stderr, "ERROR: context overflow (pos %d + %d > %d)\n",
                         pos_, n, max_seq_len_);
            return false;
        }
        chunk.assign(tokens.begin() + i, tokens.begin() + i + n);
        if (!executor_.forward(chunk.data(), n, pos_)) return false;
        i += n;
        pos_ += n;
        if (i >= tokens.size()) {
            if (!executor_.compute_logits(logits_out.data(), n - 1)) return false;
        }
    }
    return true;
}

bool InferenceSession::decode_one(int token, std::vector<float>& logits_out) {
    const int vocab = manifest_.config().vocab_size;
    logits_out.resize(vocab);
    if (pos_ + 1 > max_seq_len_) {
        std::fprintf(stderr, "ERROR: context overflow at decode (pos %d)\n", pos_);
        return false;
    }
    int32_t t = token;
    if (!executor_.forward(&t, 1, pos_)) return false;
    pos_ += 1;
    return executor_.compute_logits(logits_out.data(), 0);
}

std::vector<int> InferenceSession::generate(const std::vector<int>& prompt, int max_new,
                                            Sampler& sampler, int eos_id,
                                            const std::function<void(int)>& on_token) {
    std::vector<int> out;
    if (prompt.empty()) return out;

    const int vocab = manifest_.config().vocab_size;
    std::vector<float> logits;

    executor_.begin_sequence();  // reset expert-cache sequence records
    clock::time_point t0 = clock::now();
    if (!prefill(prompt, logits)) return out;
    telemetry_.prefill_tokens += (int)prompt.size();
    telemetry_.prefill_ms += ms_since(t0);

    // Snapshot the executor's cumulative phase timers (and cache counters) so the
    // decode-loop delta isolates the per-token decode breakdown (load vs. compute).
    const double pre_load   = executor_.expert_load_ms();
    const double pre_exp    = executor_.expert_compute_ms();
    const double pre_nonexp = executor_.nonexpert_compute_ms();
    const size_t pre_hits   = executor_.cache_hits();
    const size_t pre_misses = executor_.cache_misses();

    int tok = sampler.sample(logits.data(), vocab);
    for (int step = 0; step < max_new; ++step) {
        if (tok == eos_id) break;
        out.push_back(tok);
        if (on_token) on_token(tok);
        if (step + 1 >= max_new) break;
        clock::time_point td = clock::now();
        if (!decode_one(tok, logits)) break;
        telemetry_.decode_steps += 1;
        telemetry_.decode_ms += ms_since(td);
        tok = sampler.sample(logits.data(), vocab);
    }
    telemetry_.decode_expert_load_ms    = executor_.expert_load_ms()       - pre_load;
    telemetry_.decode_expert_compute_ms = executor_.expert_compute_ms()    - pre_exp;
    telemetry_.decode_nonexpert_ms      = executor_.nonexpert_compute_ms() - pre_nonexp;
    telemetry_.decode_cache_hits        = executor_.cache_hits()   - pre_hits;
    telemetry_.decode_cache_misses      = executor_.cache_misses() - pre_misses;
    telemetry_.expert_bytes = executor_.expert_bytes_read();
    return out;
}

bool InferenceSession::eval_logprobs(const std::vector<int>& tokens, int top_k,
                                     const std::string& out_path) {
    const int vocab = manifest_.config().vocab_size;
    if ((int)tokens.size() < 2) {
        std::fprintf(stderr, "ERROR: eval needs at least 2 tokens (got %zu)\n", tokens.size());
        return false;
    }
    if (top_k < 1) top_k = 1;
    if (top_k > vocab) top_k = vocab;

    std::FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open logprobs file %s\n", out_path.c_str());
        return false;
    }

    // Header: magic "ELB1", version, vocab_size, n_pos, top_k (all little-endian).
    const uint32_t version = 1;
    const uint32_t n_pos   = (uint32_t)tokens.size() - 1;  // last token has no target
    const uint32_t v32     = (uint32_t)vocab;
    const uint32_t k32     = (uint32_t)top_k;
    std::fwrite("ELB1", 1, 4, f);
    std::fwrite(&version, sizeof(uint32_t), 1, f);
    std::fwrite(&v32, sizeof(uint32_t), 1, f);
    std::fwrite(&n_pos, sizeof(uint32_t), 1, f);
    std::fwrite(&k32, sizeof(uint32_t), 1, f);

    std::vector<float>   logits(vocab);
    std::vector<int32_t> order(vocab);
    std::vector<int32_t> chunk;

    executor_.begin_sequence();  // reset expert-cache sequence records
    clock::time_point t0 = clock::now();
    pos_ = 0;
    size_t i = 0;
    while (i < tokens.size()) {
        int n = (int)std::min((size_t)prefill_chunk_, tokens.size() - i);
        if (pos_ + n > max_seq_len_) {
            std::fprintf(stderr, "ERROR: context overflow during eval (pos %d + %d > %d)\n",
                         pos_, n, max_seq_len_);
            std::fclose(f);
            return false;
        }
        chunk.assign(tokens.begin() + i, tokens.begin() + i + n);
        if (!executor_.forward(chunk.data(), n, pos_)) { std::fclose(f); return false; }
        for (int p = 0; p < n; ++p) {
            int g = pos_ + p;            // global position
            if (g >= (int)n_pos) break;  // no target for the final token
            if (!executor_.compute_logits(logits.data(), p)) { std::fclose(f); return false; }
            write_logprob_record(f, logits, tokens[g + 1], top_k, order);
        }
        i += n;
        pos_ += n;
    }

    telemetry_.prefill_tokens += (int)tokens.size();
    telemetry_.prefill_ms += ms_since(t0);
    telemetry_.expert_bytes = executor_.expert_bytes_read();
    std::fclose(f);
    return true;
}

}  // namespace edgemoe
