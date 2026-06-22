#include "edgemoe/expert_store.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <set>
#include <unordered_map>

namespace edgemoe {

ExpertSelection compact_experts(const std::vector<int32_t>& selected) {
    ExpertSelection s;
    std::set<int> distinct(selected.begin(), selected.end());
    s.unique.assign(distinct.begin(), distinct.end());  // sorted ascending

    std::unordered_map<int, int32_t> pos;
    pos.reserve(s.unique.size());
    for (int32_t i = 0; i < (int32_t)s.unique.size(); i++) pos[s.unique[i]] = i;

    s.remapped.resize(selected.size());
    for (size_t i = 0; i < selected.size(); i++) s.remapped[i] = pos[selected[i]];
    return s;
}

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

bool ExpertStore::open(const std::string& gguf_path) {
    close();
    fd_ = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "ERROR: ExpertStore cannot open %s\n", gguf_path.c_str());
        return false;
    }
    bytes_read_ = 0;
    return true;
}

void ExpertStore::close() {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool ExpertStore::load_slices(const TensorMeta& meta, const std::vector<int>& experts,
                              void* dst) {
    if (fd_ < 0 || !meta.is_expert || meta.expert_stride == 0) {
        std::fprintf(stderr, "ERROR: ExpertStore::load_slices invalid state for %s\n",
                     meta.name.c_str());
        return false;
    }
    auto* out = static_cast<char*>(dst);
    for (size_t c = 0; c < experts.size(); c++) {
        const int e = experts[c];
        if (e < 0 || (int64_t)e >= meta.ne[2]) {
            std::fprintf(stderr, "ERROR: expert id %d out of range for %s\n", e, meta.name.c_str());
            return false;
        }
        const size_t src = ModelManifest::expert_offset(meta, e);
        if (!read_exact(fd_, src, meta.expert_stride, out + c * meta.expert_stride)) {
            std::fprintf(stderr, "ERROR: failed reading expert %d of %s\n", e, meta.name.c_str());
            return false;
        }
        bytes_read_ += meta.expert_stride;
        if (cold_reads_) {
            // Evict the just-read range from the page cache so the next read of
            // this slice misses and goes to the actual storage device.
            ::posix_fadvise(fd_, (off_t)src, (off_t)meta.expert_stride, POSIX_FADV_DONTNEED);
        }
    }
    return true;
}

}  // namespace edgemoe
