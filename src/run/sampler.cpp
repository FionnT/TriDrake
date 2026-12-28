#include "run/sampler.h"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>

namespace tridrake {

Sampler::Sampler(Sampling settings) : s(settings), random(settings.seed ? settings.seed : std::random_device{}()) {
    s.top_k = std::max(1, s.top_k);
}

int Sampler::operator()(const float* x, int n) {
    // the top k, best first; equal scores in the order of the ids. Most of the 248,320 scores are below the k-th and skipped 16 at a time.
    const size_t k = s.temperature > 0 ? size_t(std::min(s.top_k, n)) : 1;
    best.clear();
    auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    auto offer = [&](int i) {
        const std::pair<float, int> c{x[i], i};
        if (best.size() == k && !better(c, best.back())) return;
        best.insert(std::upper_bound(best.begin(), best.end(), c, better), c);
        if (best.size() > k) best.pop_back();
    };
    int i = 0;
    for (; i < n && best.size() < k; ++i) offer(i);
    for (; i + 16 <= n; i += 16) {
        const float32x4_t m = vmaxq_f32(vmaxq_f32(vld1q_f32(x + i), vld1q_f32(x + i + 4)),
                                        vmaxq_f32(vld1q_f32(x + i + 8), vld1q_f32(x + i + 12)));
        if (vmaxvq_f32(m) > best.back().first)
            for (int j = 0; j < 16; ++j) offer(i + j);
    }
    for (; i < n; ++i) offer(i);
    if (k == 1) return best[0].second;

    // probabilities among the candidates; top-p is measured within the top k, as llama.cpp's sampler chain does
    std::vector<double> p(best.size());
    double sum = 0;
    for (size_t j = 0; j < p.size(); ++j) sum += p[j] = std::exp(double(best[j].first - best[0].first));
    size_t kept = 0;
    for (double c = 0; kept < p.size() && c < s.top_p * sum;) c += p[kept++];
    kept = std::max<size_t>(kept, 1);
    sum = 0;
    for (size_t j = 0; j < kept; ++j) sum += p[j] = std::exp(double(best[j].first - best[0].first) / s.temperature);
    double u = std::uniform_real_distribution<double>(0, sum)(random);
    for (size_t j = 0; j + 1 < kept; ++j)
        if ((u -= p[j]) < 0) return best[j].second;
    return best[kept - 1].second;
}

} // namespace tridrake
