// The routed experts of one layer for hundreds of tokens at once. Tokens that use the same expert share its weights in the cache, so one costs about
// half of what it costs in a pass of 32. For a reader whose NPU computes everything else (npu/split_part.h).
#pragma once
#include "base/buffer.h"
#include "cpu/engine.h"
#include <vector>

namespace tridrake {

class ExpertBatch {
public:
    ExpertBatch(Engine& e, int most); // tokens

    // x: [n][N_EMBD], the mixed streams. ids and share: [n][N_ACTIVE], every token's experts and their weights. out: [n][N_EMBD], the weighted sums.
    // Runs on the engine's threads and returns when it is done. false: a number that is no expert's
    bool run(int layer, int n, const float* x, const int* ids, const float* share, float* out);

private:
    static constexpr int COLUMNS = Engine::MAX_ROWS; // tokens per product

    struct Use {
        int row, slot;
    };

    // half of the hidden values of an expert, that is one block of Q8_K, for up to COLUMNS of its tokens
    struct Unit {
        int id, half, first, count;
    };

    Engine& e;
    std::vector<Use> uses[N_EXPERT];
    std::vector<Unit> units;
    Buffer<uint8_t> inputs, hidden; // both in Q8_K: [token][8 blocks], [token][slot][2 blocks]
    std::vector<float> sums[Team::MAXT];
};

} // namespace tridrake
