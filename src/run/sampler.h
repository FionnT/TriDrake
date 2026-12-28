// Choosing a token from the scores of one row: the most probable one, or a random one within top-k and top-p.
#pragma once
#include <random>
#include <utility>
#include <vector>

namespace tridrake {

struct Sampling {
    float temperature = 0; // 0 = always the most probable token
    int top_k = 20;        // at most this many candidates
    float top_p = 0.95f;   // the fewest candidates that together have this probability
    uint64_t seed = 0;     // 0 = different every time
};

class Sampler {
public:
    explicit Sampler(Sampling s);
    int operator()(const float* logits, int n);

    const Sampling& settings() const { return s; }

private:
    Sampling s;
    std::mt19937_64 random;
    std::vector<std::pair<float, int>> best; // score, token
};

} // namespace tridrake
