#include "model/pictures.h"
#include <algorithm>
#include <climits>
#include <cstring>

namespace tridrake {

const Pictures::Entry* Pictures::entry(int piece) const {
    const auto it = std::upper_bound(all.begin(), all.end(), piece, [](int t, auto& e) { return t < e->p.first; });
    if (it == all.begin()) return nullptr;
    const Entry* const e = (it - 1)->get();
    return piece - e->p.first < e->p.pieces() ? e : nullptr;
}

Picture Pictures::add(const std::string& key, int wide, int high, std::vector<float> vectors) {
    std::lock_guard<std::mutex> l(lock);
    for (auto& e : all)
        if (e->p.key == key && e->p.wide == wide && e->p.high == high) {
            if (!vectors.empty()) e->vectors = std::move(vectors);
            e->used = ++clock;
            return e->p;
        }
    auto e = std::make_unique<Entry>();
    const int first = all.empty() ? FIRST_PIECE : all.back()->p.first + all.back()->p.pieces();
    if (wide < 1 || high < 1 || wide > MOST_PIECES / high || first > INT_MAX - 2 * MOST_PIECES) return {};
    e->p = {first, wide, high, key};
    e->vectors = std::move(vectors);
    e->used = ++clock;
    all.push_back(std::move(e));
    return all.back()->p;
}

bool Pictures::find(const std::string& key, Picture& p) const {
    std::lock_guard<std::mutex> l(lock);
    for (auto& e : all)
        if (e->p.key == key && !e->vectors.empty()) {
            e->used = ++clock;
            p = e->p;
            return true;
        }
    return false;
}

Picture Pictures::of(int piece) const {
    std::lock_guard<std::mutex> l(lock);
    const Entry* const e = entry(piece);
    return e ? e->p : Picture{};
}

bool Pictures::copy(int piece, float* out) const {
    std::lock_guard<std::mutex> l(lock);
    const Entry* const e = entry(piece);
    if (!e || e->vectors.empty()) return false;
    memcpy(out, e->vectors.data() + size_t(piece - e->p.first) * N_EMBD, PIECE_BYTES);
    return true;
}

bool Pictures::any() const {
    std::lock_guard<std::mutex> l(lock);
    return !all.empty();
}

void Pictures::drop(size_t most) {
    std::lock_guard<std::mutex> l(lock);
    for (;;) {
        size_t bytes = 0;
        Entry* oldest = nullptr;
        for (auto& e : all) {
            if (e->vectors.empty()) continue;
            bytes += e->vectors.size() * sizeof(float);
            if (!oldest || e->used < oldest->used) oldest = e.get();
        }
        if (bytes <= most) return;
        std::vector<float>().swap(oldest->vectors);
    }
}

void Positions::extend(const Pictures& pictures, const int* t, int from, int n) {
    for (int i = 0; i < n; ++i) {
        if (!is_piece(t[i])) continue;
        const Picture p = pictures.of(t[i]);
        if (t[i] != p.first) continue; // the picture began earlier
        stretches.push_back({from + i, at(from + i).time, p.pieces(), p.wide, p.steps()});
    }
}

void Positions::shorten(int n) {
    while (!stretches.empty() && stretches.back().from >= n) stretches.pop_back();
}

Axes Positions::at(int place) const {
    for (auto s = stretches.rbegin(); s != stretches.rend(); ++s) {
        const int k = place - s->from;
        if (k < 0) continue;
        if (k < s->pieces) return {s->position, s->position + k / s->wide, s->position + k % s->wide};
        const int p = s->position + s->steps + k - s->pieces;
        return {p, p, p};
    }
    return {place, place, place};
}

} // namespace tridrake
