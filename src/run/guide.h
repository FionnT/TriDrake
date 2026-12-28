// Keeps an answer inside a grammar: only tokens that can go on in it are chosen. The grammar comes in llama.cpp's form (GBNF).
#pragma once
#include "run/sampler.h"
#include "run/tokenizer.h"
#include <string>
#include <vector>

struct llama_sampler;

namespace tridrake {

class Guide {
public:
    Guide(const Tokenizer& tokenizer, const std::string& grammar); // throws std::runtime_error if it cannot be read
    Guide(const Guide&) = delete;
    Guide& operator=(const Guide&) = delete;
    ~Guide();

    // The sampler's choice, if it is allowed here; otherwise its choice among the allowed tokens. The token counts as written.
    int choose(Sampler& sampler, const float* scores, int n);

private:
    bool allows(int token);

    const Tokenizer& tok;
    llama_sampler* rules;
    std::vector<float> masked;
};

} // namespace tridrake
