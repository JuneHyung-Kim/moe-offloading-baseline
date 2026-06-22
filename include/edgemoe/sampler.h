#pragma once

#include <cstdint>
#include <random>

namespace edgemoe {

class Sampler {
public:
    struct Params {
        float    temperature = 0.0f;  // 0 = greedy argmax
        int      top_k       = 40;
        float    top_p       = 0.9f;
        uint64_t seed        = 0;     // 0 = random seed
    };

    Sampler();
    explicit Sampler(const Params& params);

    int sample(const float* logits, int vocab_size);

private:
    Params params_;
    std::mt19937 rng_;
};

} // namespace edgemoe
