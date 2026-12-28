// The draft model on the GPU, for when the GPU writes: the CPU's cores would have clocked down between two steps, and a draft would take 25 ms there
// instead of 4. It reads the main model's features where the last step has left them. The choice among the best candidates stays on the CPU.
#pragma once
#include "draft/drafter.h"
#include "gpu/steps.h"

namespace tridrake {

class GpuDrafts {
public:
    GpuDrafts(GpuSteps& steps, Drafter& drafter) : steps(steps), P(steps.P), D(drafter) {}

    const char* open(); // copies the weights; returns an error text, or nullptr

    void start(); // takes over the drafter's cache
    void stop();  // and gives it back

    // As Drafter::draft, after the last step has been committed: `count` guesses after `next`. count = 0: only the features of the accepted tokens.
    const char* run(const Engine& e, int next, int count);

    double wait_ms = 0; // of the last run

private:
    static constexpr int MOST = Programs::MOST, LAYERS = Drafter::N_DRAFT_LAYER;
    static constexpr int SHORT = 32768, EXTRA = 16384,
                         WIDE = SHORT + EXTRA; // scores of a row: the short list, then single words

    GpuSteps& steps;
    Programs& P;
    Drafter& D;
    Programs::Sequence reading[MOST + 1], drafting[MOST + 1]; // features of so many tokens; so many rows

    int *where = nullptr, *ids = nullptr;
    int known_ids = 0;
    float *rows = nullptr, *read_angles = nullptr, *angles = nullptr, *scores = nullptr, *gates = nullptr;
    uint16_t *K = nullptr, *V = nullptr;
};

} // namespace tridrake
