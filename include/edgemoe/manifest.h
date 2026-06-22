#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "ggml.h"

#include "edgemoe/model_config.h"

namespace edgemoe {

// Metadata for one GGUF tensor: shape, type, and where its raw data lives in the
// file. Expert stacks (`ffn_{gate,up,down}_exps.weight`) are 3D with the expert
// dimension outermost, so each expert is a contiguous trailing slice.
struct TensorMeta {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[4] = {1, 1, 1, 1};
    int         n_dims = 0;
    size_t      file_offset = 0;  // absolute byte offset in the GGUF file
    size_t      byte_size   = 0;  // total tensor size in bytes

    bool   is_expert     = false;  // true for the 3D expert stacks
    size_t expert_stride = 0;      // bytes per expert slice (= byte_size / n_expert)
};

// Parses a GGUF file: model hyperparameters into ModelConfig and per-tensor
// TensorMeta (including per-expert slice offsets). No tensor data is read here —
// only the header and metadata.
class ModelManifest {
public:
    // Returns false and logs to stderr on any error (missing file, non-MoE
    // model, missing required keys). No silent fallback.
    bool load(const std::string& path);

    const ModelConfig& config() const { return config_; }
    const TensorMeta*  get(const std::string& name) const;
    size_t             tensor_count() const { return tensors_.size(); }

    const std::unordered_map<std::string, TensorMeta>& tensors() const { return tensors_; }

    // Absolute byte offset of expert `e` within an expert-stack tensor.
    static size_t expert_offset(const TensorMeta& m, int e) {
        return m.file_offset + (size_t)e * m.expert_stride;
    }

    void print_summary() const;

private:
    ModelConfig config_;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace edgemoe
