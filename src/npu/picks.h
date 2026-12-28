// The CPU's part of sparse attention on the NPU: which blocks a group of neighbouring queries fetches together, and which of them each
// query may see.
#pragma once
#include "ggml.h"
#include "model/spec.h"
#include <cstddef>
#include <vector>

namespace tridrake {

struct Picks {
    int first = 0, count = 0; // queries, counted within the batch
    int each = N_PICK;        // picks per query; fewer only while the text has fewer blocks
    std::vector<int>
        best; // [count][each] block numbers; after merge() their places in `blocks`, or -1 for a block that the query
              // must not see. The NPU picks such blocks when a query has fewer than `each` finished ones.
    std::vector<int> open;   // [count] the place of the unfinished block that a query stands in, or -1
    std::vector<int> blocks; // everything the group needs, ascending

    // blocks fetched, rounded up; the last one is repeated and stays masked
    int fetched() const { return int(blocks.size() + 15) & ~15; }

    // [count][fetched() * BLOCK] what is added to the scores: 0 for a visible token, minus infinity for the others. pos = the batch's first token
    void write_mask(int pos, ggml_fp16_t* mask) const;
};

// Fills in `blocks` and `open` and renumbers `best`. A group that would need more than `most` blocks becomes two groups, and so on; up to
// most / (N_PICK + 1) queries always fit. `where` is working space.
std::vector<Picks> merge(Picks group, int pos, int most, std::vector<int>& where);

} // namespace tridrake
