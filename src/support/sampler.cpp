#include "edgemoe/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace edgemoe {

Sampler::Sampler() : Sampler(Params{}) {}

Sampler::Sampler(const Params& params) : params_(params) {
    if (params_.seed != 0) {
        rng_.seed(params_.seed);
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }
}

int Sampler::sample(const float* logits, int vocab_size) {
    // Greedy argmax when temperature is zero
    if (params_.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    // Temperature-scaled copy
    std::vector<float> probs(vocab_size);
    for (int i = 0; i < vocab_size; i++) {
        probs[i] = logits[i] / params_.temperature;
    }

    // Top-k: keep only top_k highest logits
    if (params_.top_k > 0 && params_.top_k < vocab_size) {
        std::vector<int> idx(vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + params_.top_k, idx.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });

        float threshold = probs[idx[params_.top_k - 1]];
        for (int i = 0; i < vocab_size; i++) {
            if (probs[i] < threshold) probs[i] = -INFINITY;
        }
    }

    // Softmax
    float max_val = *std::max_element(probs.begin(), probs.end());
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        probs[i] = std::exp(probs[i] - max_val);
        sum += probs[i];
    }
    for (int i = 0; i < vocab_size; i++) {
        probs[i] /= sum;
    }

    // Top-p (nucleus): keep smallest set of tokens whose cumulative prob >= top_p
    if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
        std::vector<int> idx(vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return probs[a] > probs[b]; });

        float cumulative = 0.0f;
        int cutoff = vocab_size;
        for (int i = 0; i < vocab_size; i++) {
            cumulative += probs[idx[i]];
            if (cumulative >= params_.top_p) {
                cutoff = i + 1;
                break;
            }
        }

        // Zero out tokens below cutoff
        for (int i = cutoff; i < vocab_size; i++) {
            probs[idx[i]] = 0.0f;
        }

        // Renormalize
        sum = 0.0f;
        for (int i = 0; i < vocab_size; i++) sum += probs[i];
        if (sum > 0.0f) {
            for (int i = 0; i < vocab_size; i++) probs[i] /= sum;
        }
    }

    // Sample from distribution
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return dist(rng_);
}

} // namespace edgemoe
