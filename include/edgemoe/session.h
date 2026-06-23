#pragma once

#include <functional>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "edgemoe/executor.h"
#include "edgemoe/kv_cache.h"
#include "edgemoe/manifest.h"
#include "edgemoe/resident_weights.h"
#include "edgemoe/sampler.h"
#include "edgemoe/telemetry.h"

namespace edgemoe {

// Owns the backend and every engine component, and drives generation
// (prefill the prompt, then decode one token at a time).
class InferenceSession {
public:
    struct Config {
        std::string model_path;
        int max_seq_len = 0;    // 0 => model context_length
        int prefill_chunk = 256;
        int n_threads = 4;
        bool cold_reads = false;  // force page-cache-missing reads (drop after read)
        int cache_experts = 0;    // resident expert-cache capacity in slots (0 = off)
    };

    InferenceSession() = default;
    ~InferenceSession() { destroy(); }

    InferenceSession(const InferenceSession&) = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    bool init(const Config& cfg);
    void destroy();

    const ModelConfig&   model_config() const { return manifest_.config(); }
    const ModelManifest& manifest()     const { return manifest_; }
    const Telemetry&     telemetry()    const { return telemetry_; }

    // Generate up to max_new tokens after the prompt. Stops early on eos_id
    // (pass -1 to disable). Returns the generated token ids (prompt excluded);
    // on_token streams each as it is produced.
    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              Sampler& sampler, int eos_id = -1,
                              const std::function<void(int)>& on_token = {});

    // Teacher-forced evaluation. Runs the full token sequence through the model
    // and writes, for every position i in [0, n-1), the next-token logprob of
    // tokens[i+1] together with the top-k logprobs at that position, in the
    // compact .logprobs binary format consumed by the bench harness (header
    // "ELB1": version, vocab_size, n_pos, top_k; then per position the target
    // id+logprob and the top-k id+logprob arrays, all little-endian). No
    // sampling, no generation. Updates prefill telemetry. Returns false on I/O
    // or context-overflow errors.
    bool eval_logprobs(const std::vector<int>& tokens, int top_k,
                       const std::string& out_path);

private:
    ModelManifest   manifest_;
    ResidentWeights resident_;
    KVCacheManager  kv_;
    BlockExecutor   executor_;

    ggml_backend_t             backend_ = nullptr;
    ggml_backend_buffer_type_t buft_    = nullptr;
    Telemetry                  telemetry_;
    int max_seq_len_   = 0;
    int prefill_chunk_ = 256;

    // Run the prompt/continuation tokens through the model, returning the
    // next-token logits (from the last position). Advances the KV position.
    bool prefill(const std::vector<int>& tokens, std::vector<float>& logits_out);
    bool decode_one(int token, std::vector<float>& logits_out);

    int pos_ = 0;  // number of tokens currently in the KV cache
};

}  // namespace edgemoe
