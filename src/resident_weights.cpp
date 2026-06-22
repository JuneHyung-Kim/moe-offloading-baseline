#include "edgemoe/resident_weights.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <vector>

#include "ggml-alloc.h"

namespace edgemoe {

// pread the full [offset, offset+size) range into dst, retrying short reads.
static bool read_exact(int fd, size_t offset, size_t size, void* dst) {
    auto* p = static_cast<char*>(dst);
    size_t done = 0;
    while (done < size) {
        ssize_t n = ::pread(fd, p + done, size - done, (off_t)(offset + done));
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

bool ResidentWeights::load(const ModelManifest& manifest,
                           const std::string& gguf_path,
                           ggml_backend_buffer_type_t buft) {
    const auto& all = manifest.tensors();

    // One descriptor per non-expert tensor; no_alloc so the buffer is allocated
    // in a single shot below.
    size_t n_resident = 0;
    for (const auto& kv : all) {
        if (!kv.second.is_expert) ++n_resident;
    }

    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * (n_resident + 1);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) {
        std::fprintf(stderr, "ERROR: ResidentWeights ggml_init failed\n");
        return false;
    }

    for (const auto& kv : all) {
        const TensorMeta& m = kv.second;
        if (m.is_expert) continue;
        ggml_tensor* t = ggml_new_tensor(ctx_, m.type, m.n_dims, m.ne);
        ggml_set_name(t, m.name.c_str());
        tensors_[m.name] = t;
    }

    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, buft);
    if (!buf_) {
        std::fprintf(stderr, "ERROR: ResidentWeights buffer alloc failed\n");
        destroy();
        return false;
    }
    total_bytes_ = ggml_backend_buffer_get_size(buf_);

    int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "ERROR: ResidentWeights cannot open %s\n", gguf_path.c_str());
        destroy();
        return false;
    }

    std::vector<char> staging;
    bool ok = true;
    for (const auto& kv : all) {
        const TensorMeta& m = kv.second;
        if (m.is_expert) continue;
        ggml_tensor* t = tensors_[m.name];
        if (m.byte_size != ggml_nbytes(t)) {
            std::fprintf(stderr, "ERROR: size mismatch for %s (gguf %zu, ggml %zu)\n",
                         m.name.c_str(), m.byte_size, ggml_nbytes(t));
            ok = false;
            break;
        }
        staging.resize(m.byte_size);
        if (!read_exact(fd, m.file_offset, m.byte_size, staging.data())) {
            std::fprintf(stderr, "ERROR: read failed for %s\n", m.name.c_str());
            ok = false;
            break;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, m.byte_size);
    }
    ::close(fd);

    if (!ok) {
        destroy();
        return false;
    }
    return true;
}

void ResidentWeights::destroy() {
    if (buf_) {
        ggml_backend_buffer_free(buf_);
        buf_ = nullptr;
    }
    if (ctx_) {
        ggml_free(ctx_);
        ctx_ = nullptr;
    }
    tensors_.clear();
    total_bytes_ = 0;
}

ggml_tensor* ResidentWeights::get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? it->second : nullptr;
}

}  // namespace edgemoe
