#include "npu/picks.h"
#include <algorithm>

namespace tridrake {
namespace {

constexpr ggml_fp16_t ZERO = 0, NEVER = 0xFC00;

bool merge_one(Picks& k, int pos, int most, std::vector<int>& where) {
    k.blocks.clear();
    auto need = [&](int b) {
        if (b >= (int) where.size()) where.resize(b + 1, -1);
        if (where[b] < 0) {
            where[b] = 0;
            k.blocks.push_back(b);
        }
    };
    auto unfinished = [&](int r) { // the block of query r, if the query sees only a part of it
        const int p = pos + k.first + r;
        return (p + 1) % BLOCK ? p / BLOCK : -1;
    };
    for (int r = 0; r < k.count; ++r) {
        const int finished = (pos + k.first + r + 1) / BLOCK;
        for (int i = 0; i < k.each; ++i) {
            int& b = k.best[size_t(r) * k.each + i];
            if (b >= finished) b = -1;
            if (b >= 0) need(b);
        }
    }
    for (int r = 0; r < k.count; ++r)
        if (const int b = unfinished(r); b >= 0) need(b);
    const bool fits = (int) k.blocks.size() <= most || k.count == 1;
    if (fits) {
        std::sort(k.blocks.begin(), k.blocks.end());
        for (size_t i = 0; i < k.blocks.size(); ++i) where[k.blocks[i]] = (int) i;
        for (int& b : k.best)
            if (b >= 0) b = where[b];
        k.open.assign(k.count, -1);
        for (int r = 0; r < k.count; ++r)
            if (const int b = unfinished(r); b >= 0) k.open[r] = where[b];
    }
    for (int b : k.blocks) where[b] = -1;
    return fits;
}

} // namespace

std::vector<Picks> merge(Picks group, int pos, int most, std::vector<int>& where) {
    std::vector<Picks> done, todo;
    todo.push_back(std::move(group));
    while (!todo.empty()) {
        Picks k = std::move(todo.back());
        todo.pop_back();
        if (merge_one(k, pos, most, where)) {
            done.push_back(std::move(k));
            continue;
        }
        const int half = k.count / 2;
        const auto middle = k.best.begin() + size_t(half) * k.each;
        Picks a, b;
        a.each = b.each = k.each;
        a.first = k.first;
        a.count = half;
        a.best.assign(k.best.begin(), middle);
        b.first = k.first + half;
        b.count = k.count - half;
        b.best.assign(middle, k.best.end());
        todo.push_back(std::move(b)); // the first half comes out first
        todo.push_back(std::move(a));
    }
    return done;
}

void Picks::write_mask(int pos, ggml_fp16_t* mask) const {
    const size_t wide = size_t(fetched()) * BLOCK;
    std::fill_n(mask, wide * count, NEVER);
    for (int r = 0; r < count; ++r) {
        ggml_fp16_t* m = mask + r * wide;
        for (int i = 0; i < each; ++i)
            if (const int b = best[size_t(r) * each + i]; b >= 0) std::fill_n(m + size_t(b) * BLOCK, BLOCK, ZERO);
        if (open[r] >= 0) std::fill_n(m + size_t(open[r]) * BLOCK, (pos + first + r) % BLOCK + 1, ZERO);
    }
}

} // namespace tridrake
