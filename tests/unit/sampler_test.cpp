#include "run/sampler.h"
#include "test.h"

using namespace tridrake;

TEST(greedy_takes_the_first_of_the_best) {
    std::vector<float> x(1000, -1.f);
    x[700] = x[300] = 5;
    Sampler s({});
    CHECK(s(x.data(), 1000) == 300);
}

TEST(sampling_follows_the_probabilities_within_top_k_and_top_p) {
    std::vector<float> x(5000, -20.f);
    // probabilities 0.5, 0.3, 0.15, 0.05 spread over the vocabulary
    const int at[4] = {4999, 17, 2048, 33};
    const double p[4] = {0.5, 0.3, 0.15, 0.05};
    for (int i = 0; i < 4; ++i) x[at[i]] = (float) std::log(p[i]);
    auto count = [&](Sampling o, int token) {
        o.temperature = 1;
        o.seed = 42;
        Sampler s(o);
        int n = 0;
        for (int i = 0; i < 20000; ++i) n += s(x.data(), 5000) == token;
        return n / 20000.;
    };
    CHECK(std::fabs(count({.top_k = 4, .top_p = 1}, at[0]) - 0.5) < 0.02);
    CHECK(std::fabs(count({.top_k = 4, .top_p = 1}, at[3]) - 0.05) < 0.01);
    CHECK(count({.top_k = 3, .top_p = 1}, at[3]) == 0);
    CHECK(std::fabs(count({.top_k = 2, .top_p = 1}, at[1]) - 0.375) < 0.02);
    CHECK(count({.top_k = 4, .top_p = 0.7f}, at[2]) == 0);
    CHECK(count({.top_k = 4, .top_p = 0.7f}, at[1]) > 0.3);
}
