#pragma once

#include <string>
#include <unordered_map>

#include "ggml.h"
#include "ggml-backend.h"

#include "edgemoe/manifest.h"

namespace edgemoe {

// Holds every non-expert weight resident in a single backend buffer for the
// whole session: embeddings, attention, norms, the router (ffn_gate_inp), and
// the LM head. Expert stacks are deliberately excluded — they are offloaded and
// read on demand elsewhere.
//
// Each tensor is a persistent ggml_tensor whose data lives in the buffer; graph
// builders reference these tensors directly, and the graph allocator treats them
// as external (already allocated) inputs.
class ResidentWeights {
public:
    ResidentWeights() = default;
    ~ResidentWeights() { destroy(); }

    ResidentWeights(const ResidentWeights&) = delete;
    ResidentWeights& operator=(const ResidentWeights&) = delete;

    // Allocates the buffer for all non-expert tensors and pread-loads their data
    // from the GGUF file. Returns false and logs on error.
    bool load(const ModelManifest& manifest, const std::string& gguf_path,
              ggml_backend_buffer_type_t buft);

    void destroy();

    // Resident tensor descriptor, or nullptr if the name is not resident
    // (e.g. an expert stack).
    ggml_tensor* get(const std::string& name) const;

    size_t total_bytes() const { return total_bytes_; }
    size_t tensor_count() const { return tensors_.size(); }

private:
    ggml_context*         ctx_ = nullptr;   // descriptors (no_alloc)
    ggml_backend_buffer_t buf_ = nullptr;   // owns tensor data
    std::unordered_map<std::string, ggml_tensor*> tensors_;
    size_t total_bytes_ = 0;
};

}  // namespace edgemoe
