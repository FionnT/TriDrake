#include "npu/picks.h"
#include "test.h"
#include <random>
#include <set>

using namespace tridrake;

// what every query sees after merging, as cache rows, must be its own picks and the tokens of its unfinished block
static void check_groups(int pos, int first, int count, int most, size_t groups_at_least) {
    std::mt19937 rnd(pos + count);
    Picks all;
    all.first = first;
    all.count = count;
    all.each = std::min(N_PICK, round_context(pos + first + count) / BLOCK);
    std::vector<std::set<int>> want(count);
    for (int r = 0; r < count; ++r) {
        const int p = pos + first + r, finished = (p + 1) / BLOCK;
        std::set<int> blocks;
        if (finished <= all.each) // it sees them all, and the NPU fills up with blocks that it must not see
            for (int b = 0; b < all.each; ++b) blocks.insert(b);
        while ((int) blocks.size() < all.each) blocks.insert(int(rnd() % finished));
        for (int b : blocks) {
            all.best.push_back(b);
            for (int i = 0; b < finished && i < BLOCK; ++i) want[r].insert(b * BLOCK + i);
        }
        for (int t = finished * BLOCK; t <= p; ++t) want[r].insert(t);
    }
    std::vector<int> where;
    const std::vector<Picks> groups = merge(all, pos, most, where);
    CHECK(groups.size() >= groups_at_least);
    int next = first;
    bool same = true, small = true;
    for (const Picks& k : groups) {
        CHECK(k.first == next);
        next += k.count;
        small = small && (int) k.blocks.size() <= most;
        std::vector<int> ids = k.blocks;
        ids.resize(k.fetched(), ids.back());
        std::vector<ggml_fp16_t> mask(size_t(k.fetched()) * BLOCK * k.count);
        k.write_mask(pos, mask.data());
        for (int r = 0; r < k.count; ++r) {
            std::set<int> seen;
            int open = 0;
            for (int i = 0; i < k.fetched() * BLOCK; ++i)
                if (!mask[size_t(r) * k.fetched() * BLOCK + i]) {
                    seen.insert(ids[i / BLOCK] * BLOCK + i % BLOCK);
                    ++open;
                }
            // no token twice: the repeated last block must stay masked
            same = same && seen == want[k.first - first + r] && open == (int) seen.size();
        }
    }
    CHECK(next == first + count);
    CHECK(same);
    CHECK(small);
}

TEST(a_group_of_queries_sees_exactly_its_picks) {
    check_groups(4096, 0, 64, 8192, 1);
    check_groups(4097, 128, 64, 8192, 1); // starts inside a block
    check_groups(9999, 1535, 33, 8192, 1);
    check_groups(5003, 7, 1, 8192, 1); // the last token only
}

TEST(a_group_at_the_start_of_a_text_sees_all_of_it) {
    check_groups(0, 0, 48, 8192, 1);
    check_groups(0, 0, 1, 8192, 1);
    check_groups(300, 64, 64, 8192, 1);
    check_groups(2040, 0, 64, 8192, 1); // from here on there are more blocks than picks
}

TEST(queries_with_too_little_in_common_are_split) {
    check_groups(100000, 0, 64, 4200, 2);
    check_groups(100001, 64, 37, 1100, 8);
}
