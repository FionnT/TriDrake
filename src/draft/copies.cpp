#include "draft/copies.h"
#include <algorithm>

namespace tridrake {

size_t Copies::slot(const int* before, int last) const {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < WIDE; ++i) h = (h ^ uint32_t(before[i])) * 1099511628211ull;
    h = (h ^ uint32_t(last)) * 1099511628211ull;
    return size_t(h ^ (h >> 29)) & (behind.size() - 1);
}

void Copies::follow(const std::vector<int>& text) {
    size_t from = all.size();
    if (text.size() * 2 > behind.size()) { // twice as large as needed, so that this is rare
        size_t size = 4096;
        while (size < text.size() * 4) size *= 2;
        behind.assign(size, 0);
        from = 0;
    }
    all.insert(all.end(), text.begin() + (ptrdiff_t) all.size(), text.end());
    for (size_t end = std::max(from + 1, size_t(KEY)); end <= all.size(); ++end)
        behind[slot(&all[end - KEY], all[end - 1])] = (int) end;
}

int Copies::same_before(int at, int next) const {
    if (all[at - 1] != next) return 0;
    int n = 1;
    const int end = (int) all.size();
    while (n < STRICTEST && at - 1 - n >= 0 && end - n >= 0 && all[at - 1 - n] == all[end - n]) ++n;
    return n;
}

int Copies::guess(int next, int most, int* out) {
    const int end = (int) all.size();
    if (end < KEY) return 0;
    const int at = behind[slot(&all[end - WIDE], next)];
    if (!at) return 0;
    const int same = same_before(at, next);
    if (same < need) return 0;
    const int count = std::min({most, same >= CERTAIN ? most : USUAL, end - at});
    std::copy_n(all.begin() + at, count, out);
    return count;
}

void Copies::result(int right) {
    need = right < 2 ? std::min(need * 2, STRICTEST) : KEY;
}

} // namespace tridrake
