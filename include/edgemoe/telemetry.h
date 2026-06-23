#pragma once

#include <cstddef>
#include <string>

namespace edgemoe {

// Lightweight observability for the two operational metrics that matter most for
// a DRAM-constrained expert-offloading engine:
//   - init cost: how long the always-resident weights take to load, and how much
//     DRAM they (plus the KV cache) permanently occupy;
//   - per-token offloading cost: how many expert bytes are read from flash.
struct Telemetry {
    // Init-time.
    double resident_load_ms = 0.0;  // time to load all non-expert weights
    size_t resident_bytes   = 0;    // always-resident weight DRAM
    size_t kv_bytes         = 0;    // KV cache DRAM

    // Prefill.
    int    prefill_tokens = 0;
    double prefill_ms     = 0.0;

    // Decode.
    int    decode_steps = 0;
    double decode_ms    = 0.0;

    // Decode-phase wall-clock split, isolated to the decode loop. This is the
    // load:compute ratio that bounds how much an expert cache / mixed precision /
    // prefetch can help: on a flash-offloaded edge device expert load is expected
    // to dominate. Sums over the decode loop; divide by decode_steps for per-token.
    double decode_expert_load_ms    = 0.0;  // flash read + stage of selected experts
    double decode_expert_compute_ms = 0.0;  // expert SwiGLU matmuls
    double decode_nonexpert_ms      = 0.0;  // attention + router + LM head

    // Resident expert cache (when enabled). Decode-phase hit/miss counts over
    // per-distinct-expert residency queries; cache_bytes is the DRAM the slots
    // occupy. The hit rate is the fraction of selected experts already resident —
    // i.e. the re-reads the cache eliminates.
    size_t decode_cache_hits   = 0;
    size_t decode_cache_misses = 0;
    size_t cache_bytes         = 0;

    // Flash I/O for offloaded experts (cumulative over the run).
    size_t expert_bytes = 0;

    void print_summary() const;            // human-readable table to stderr
    void write_json(const std::string& path) const;  // machine-readable, for the bench harness
};

}  // namespace edgemoe
