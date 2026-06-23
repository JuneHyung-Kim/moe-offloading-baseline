#include "edgemoe/telemetry.h"

#include <cstdio>

namespace edgemoe {

static double mb(size_t bytes) { return bytes / (1024.0 * 1024.0); }

void Telemetry::print_summary() const {
    std::fprintf(stderr, "\n=== Telemetry ===\n");
    std::fprintf(stderr, "  Resident weights : %.1f MB loaded in %.1f ms\n",
                 mb(resident_bytes), resident_load_ms);
    std::fprintf(stderr, "  KV cache         : %.1f MB\n", mb(kv_bytes));
    std::fprintf(stderr, "  Always-resident  : %.1f MB (weights + KV)\n",
                 mb(resident_bytes + kv_bytes));
    if (cache_bytes > 0) {
        std::fprintf(stderr, "  Expert cache     : %.1f MB resident slots\n", mb(cache_bytes));
    }

    if (prefill_tokens > 0) {
        std::fprintf(stderr, "  Prefill          : %d tokens in %.1f ms (%.1f ms/tok)\n",
                     prefill_tokens, prefill_ms, prefill_ms / prefill_tokens);
    }
    if (decode_steps > 0) {
        std::fprintf(stderr, "  Decode           : %d tokens, %.1f ms/tok\n",
                     decode_steps, decode_ms / decode_steps);
        const double d = (double)decode_steps;
        const double split = decode_expert_load_ms + decode_expert_compute_ms + decode_nonexpert_ms;
        const double pct = split > 0.0 ? 100.0 / split : 0.0;
        std::fprintf(stderr,
            "    expert load    : %6.2f ms/tok (%.1f%%)\n"
            "    expert compute : %6.2f ms/tok (%.1f%%)\n"
            "    non-expert     : %6.2f ms/tok (%.1f%%)\n",
            decode_expert_load_ms / d,    decode_expert_load_ms * pct,
            decode_expert_compute_ms / d, decode_expert_compute_ms * pct,
            decode_nonexpert_ms / d,      decode_nonexpert_ms * pct);

        const size_t queries = decode_cache_hits + decode_cache_misses;
        if (queries > 0) {
            std::fprintf(stderr,
                "    expert cache   : %.1f%% hit (%zu hits / %zu misses per %d tok)\n",
                100.0 * decode_cache_hits / queries,
                decode_cache_hits, decode_cache_misses, decode_steps);
        }
    }

    int total_tokens = prefill_tokens + decode_steps;
    if (total_tokens > 0) {
        std::fprintf(stderr, "  Expert I/O       : %.1f MB total (%.2f MB/tok from flash)\n",
                     mb(expert_bytes), mb(expert_bytes) / total_tokens);
    }
}

void Telemetry::write_json(const std::string& path) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot open metrics json %s\n", path.c_str());
        return;
    }
    const double decode_ms_per_tok = decode_steps > 0 ? decode_ms / decode_steps : 0.0;
    const double prefill_ms_per_tok = prefill_tokens > 0 ? prefill_ms / prefill_tokens : 0.0;
    const int    total_tokens       = prefill_tokens + decode_steps;
    const double expert_mb_per_tok  = total_tokens > 0 ? mb(expert_bytes) / total_tokens : 0.0;
    std::fprintf(f,
        "{\n"
        "  \"resident_load_ms\": %.3f,\n"
        "  \"resident_bytes\": %zu,\n"
        "  \"kv_bytes\": %zu,\n"
        "  \"prefill_tokens\": %d,\n"
        "  \"prefill_ms\": %.3f,\n"
        "  \"prefill_ms_per_tok\": %.3f,\n"
        "  \"decode_steps\": %d,\n"
        "  \"decode_ms\": %.3f,\n"
        "  \"decode_ms_per_tok\": %.3f,\n"
        "  \"decode_expert_load_ms\": %.3f,\n"
        "  \"decode_expert_compute_ms\": %.3f,\n"
        "  \"decode_nonexpert_ms\": %.3f,\n"
        "  \"decode_cache_hits\": %zu,\n"
        "  \"decode_cache_misses\": %zu,\n"
        "  \"cache_bytes\": %zu,\n"
        "  \"expert_bytes\": %zu,\n"
        "  \"expert_mb_per_tok\": %.4f\n"
        "}\n",
        resident_load_ms, resident_bytes, kv_bytes,
        prefill_tokens, prefill_ms, prefill_ms_per_tok,
        decode_steps, decode_ms, decode_ms_per_tok,
        decode_expert_load_ms, decode_expert_compute_ms, decode_nonexpert_ms,
        decode_cache_hits, decode_cache_misses, cache_bytes,
        expert_bytes, expert_mb_per_tok);
    std::fclose(f);
}

}  // namespace edgemoe
