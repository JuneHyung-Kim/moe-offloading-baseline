#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgemoe/manifest.h"

namespace edgemoe {

// Compacted expert selection. `unique` is the sorted set of distinct expert ids
// the router chose across all tokens; `remapped` has the same shape as the input
// selection but each id is replaced by its position in `unique`. The expert
// stage loads only `unique` experts into a small buffer and indexes them with
// `remapped`. Invariant: selected[i] == unique[remapped[i]].
struct ExpertSelection {
    std::vector<int>     unique;
    std::vector<int32_t> remapped;
};

ExpertSelection compact_experts(const std::vector<int32_t>& selected);

// Reads individual expert slices from the GGUF file on demand. The non-expert
// weights live in DRAM (see ResidentWeights); only experts are offloaded here.
class ExpertStore {
public:
    ExpertStore() = default;
    ~ExpertStore() { close(); }

    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    bool open(const std::string& gguf_path);
    void close();

    // Force cold reads (benchmarking): after each slice read, drop it from the
    // OS page cache (posix_fadvise DONTNEED) so the next read of that slice
    // misses the cache and goes to the actual storage device instead of DRAM.
    // Off by default (reads served from the page cache when present). This is
    // how the warm-cache vs. device-read regimes are compared; it does not slow
    // the device down, it only forces reads to actually reach it.
    void set_cold_reads(bool c) { cold_reads_ = c; }

    // Read the slices for `experts` from the 3D stack `meta`, in the given order,
    // into `dst` (slice c at byte offset c * meta.expert_stride). `dst` must hold
    // at least experts.size() * meta.expert_stride bytes. Returns false on error.
    bool load_slices(const TensorMeta& meta, const std::vector<int>& experts, void* dst);

    size_t bytes_read() const { return bytes_read_; }

private:
    int    fd_         = -1;
    size_t bytes_read_ = 0;
    bool   cold_reads_ = false;
};

}  // namespace edgemoe
