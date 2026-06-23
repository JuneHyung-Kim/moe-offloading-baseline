#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "edgemoe/expert_store.h"
#include "edgemoe/manifest.h"

namespace edgemoe {

// A resident, DRAM-side cache of expert weight slices, shared across all layers
// (global topology: a slot may hold any layer's expert; the key is (layer,
// expert)). It turns the offloaded engine's per-token re-reads of the selected
// experts into cache hits: only a miss reaches flash.
//
// The cache buffer *is* the mul_mat_id expert stack. A slot holds one expert's
// gate+up+down (loaded/evicted atomically); the `ids` tensor maps each token's
// selected expert to the slot that holds it. mul_mat_id over the C-slot buffer
// only gathers the referenced rows, so a large cache does not slow compute.
//
// Replacement is the paper's Least Costly Used (LCU) policy (Eq. 4). With a
// single precision the cost term of Eq. 3 is dormant (C_t = H_t, the use count),
// so eviction is by normalized use frequency plus a layer-distance recency bonus
// for experts used in the previous forward pass. Records are sequence-scoped and
// reset per sequence; the slot contents persist.
//
// The cache is purely a loading optimization: it never changes which experts a
// token uses or how they combine, so output is bit-identical to the no-cache
// path. Eviction quality affects only the miss count (flash bytes), not results.
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache() { destroy(); }

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Allocate `capacity` persistent global slots from `buft`. `capacity == 0`
    // leaves the cache disabled (engine uses the streaming path). A non-zero
    // capacity must be >= n_expert: a single layer step may select up to n_expert
    // distinct experts and they must be co-resident for one mul_mat_id. Returns
    // false on a floor violation or allocation failure (no silent clamp).
    bool init(const ModelManifest& manifest, ggml_backend_buffer_type_t buft, int capacity);
    void destroy();
    bool enabled() const { return capacity_ > 0; }

    // The persistent expert stacks, consumed as the mul_mat_id `as` in Graph B.
    ggml_tensor* gate() const { return gate_; }
    ggml_tensor* up()   const { return up_; }
    ggml_tensor* down() const { return down_; }

    // Sequence-level record lifecycle (Eq. 4 bookkeeping). Slots are not cleared.
    void begin_sequence();                  // reset use counts H, last-pass set F, T
    void begin_forward_pass(int n_tokens);  // advance the token normalizer T
    void end_forward_pass();                // roll this pass's used set into F

    // Per-layer-step residency. Order per layer: begin_layer_step(), then
    // ensure_resident() for each distinct selected expert, then slot_of() to build
    // the ids, then record_use() with the full per-token selection.
    void begin_layer_step();                // unpin the previous step's slots
    // Make expert `e` of `layer` resident, loading the missing slices from `store`
    // (evicting the lowest-priority unpinned slot if full). Pins the slot for this
    // step. Returns the slot index, or -1 on error.
    int  ensure_resident(int layer, int expert, ExpertStore& store,
                         const TensorMeta& gate_m, const TensorMeta& up_m,
                         const TensorMeta& down_m, bool& was_miss);
    int  slot_of(int layer, int expert) const {
        return slot_of_[(size_t)layer * n_expert_ + expert];
    }
    void record_use(int layer, const std::vector<int32_t>& selected);

    // Cumulative telemetry.
    size_t hits()        const { return hits_; }
    size_t misses()      const { return misses_; }
    size_t cache_bytes() const { return cache_bytes_; }

private:
    struct SlotMeta { int layer = -1; int expert = -1; bool valid = false; };

    int  pick_victim(int cur_layer) const;
    bool load_slot(int slot, int expert, ExpertStore& store, const TensorMeta& gate_m,
                   const TensorMeta& up_m, const TensorMeta& down_m);
    void pin(int slot);

    int n_layers_ = 0;
    int n_expert_ = 0;
    int capacity_ = 0;

    ggml_context*         ctx_  = nullptr;
    ggml_backend_buffer_t buf_  = nullptr;
    ggml_tensor*          gate_ = nullptr;
    ggml_tensor*          up_   = nullptr;
    ggml_tensor*          down_ = nullptr;
    size_t gate_stride_ = 0;
    size_t up_stride_   = 0;
    size_t down_stride_ = 0;

    std::vector<int32_t>  slot_of_;   // [n_layers*n_expert] -> slot, or -1 if absent
    std::vector<SlotMeta> meta_;      // [capacity] -> what each slot holds
    std::vector<int>      free_slots_;

    std::vector<int32_t>    H_;          // [n_layers*n_expert] use frequency this sequence
    std::unordered_set<int> used_last_;  // (layer*n_expert+e) used in the previous forward pass
    std::unordered_set<int> used_cur_;   // ... in the current forward pass
    double                  T_ = 0.0;    // tokens processed this sequence (Eq. 4 normalizer)

    std::vector<uint8_t> pinned_;        // [capacity] resident for the current layer step
    std::vector<int>     pinned_list_;

    std::vector<char> staging_;          // host buffer for one expert's slice

    size_t hits_        = 0;
    size_t misses_      = 0;
    size_t cache_bytes_ = 0;
};

}  // namespace edgemoe
