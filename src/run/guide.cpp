#include "run/guide.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tridrake {

Guide::Guide(const Tokenizer& tokenizer, const std::string& grammar)
    : tok(tokenizer), rules(llama_sampler_init_grammar(tokenizer.vocabulary(), grammar.c_str(), "root")) {
    if (!rules) throw std::runtime_error("the prescribed format could not be turned into rules");
}

Guide::~Guide() {
    if (rules) llama_sampler_free(rules);
}

bool Guide::allows(int token) {
    llama_token_data d{token, 0, 0};
    llama_token_data_array all{&d, 1, -1, false};
    llama_sampler_apply(rules, &all);
    return d.logit != -INFINITY;
}

int Guide::choose(Sampler& sampler, const float* scores, int n) {
    int t = sampler(scores, n);
    if (!allows(t)) {
        // Looking at every token takes long, and the likeliest that are allowed are usually among the first few hundred.
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        for (int few : {512, n}) {
            std::nth_element(order.begin(), order.begin() + few - 1, order.end(),
                             [&](int a, int b) { return scores[a] > scores[b]; });
            std::vector<llama_token_data> d(few);
            for (int i = 0; i < few; ++i) d[i] = {order[i], scores[order[i]], 0};
            llama_token_data_array all{d.data(), d.size(), -1, false};
            llama_sampler_apply(rules, &all);
            masked.assign(n, -INFINITY);
            bool any = false;
            for (auto& x : d) {
                masked[x.id] = x.logit;
                any = any || x.logit != -INFINITY;
            }
            if (any) break;
        }
        t = sampler(masked.data(), n);
    }
    if (!tok.ends_text(t)) llama_sampler_accept(rules, t);
    return t;
}

} // namespace tridrake
