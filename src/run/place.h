// A place in a text that the engine can go back to: everything that engine and drafter know there, except the rows of the cache. 85 MB.
//
// The DeltaNet layers keep one state, not one per token, so without a Place there is no way back but to read the text again.
#pragma once
#include "draft/drafter.h"
#include <vector>

namespace tridrake {

class Place {
public:
    // where the engine is now, after a finished pass or settle(). scores: keep those for the next token as well.
    Place(Engine& e, const Drafter* d, bool scores);

    // The engine must hold the text of this place, at least up to it, and the rows of the cache must be the text's.
    void restore(Engine& e, Drafter* d) const;

    const int n; // tokens before it
    size_t bytes() const;

    bool scored() const { return !logits.empty(); } // it knows what the next token will be

private:
    static constexpr int LOOK_BACK = 9; // tokens the convolutions look back: 9 in the n-gram layer, 3 in the others

    std::vector<float> delta, conv, ngram, index_raw, logits;
    int next;
    float nextv;
    std::vector<f16> K, V; // the drafter's cache
    int have = 0;
    size_t extra = 0;
};

} // namespace tridrake
