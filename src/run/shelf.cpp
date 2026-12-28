#include "run/shelf.h"
#include "base/windows.h"
#include <algorithm>
#include <new>
#include <set>

namespace tridrake {

// memory that Windows can still give without taking it from somebody
static double free_gib() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return std::min(m.ullAvailPhys, m.ullAvailPageFile) / 1073741824.;
}

size_t Shelf::bytes() const {
    std::set<const Place*> places;
    for (auto& x : kept) {
        places.insert(x->c.end.get());
        for (auto& m : x->c.marks) places.insert(m.get());
    }
    size_t sum = used;
    for (const Place* p : places)
        if (p) sum += p->bytes();
    return sum;
}

void Shelf::drop(const Item* x) {
    const auto it = std::find_if(kept.begin(), kept.end(), [&](auto& k) { return k.get() == x; });
    clock = std::max(clock, x->worth);
    used -= x->bytes;
    kept.erase(it);
}

bool Shelf::fits(size_t more, const Item* wanted) {
    while (bytes() + more > most || (leave > 0 && free_gib() - more / 1073741824. < leave)) {
        const auto least =
            std::min_element(kept.begin(), kept.end(), [](auto& a, auto& b) { return a->worth < b->worth; });
        if (least == kept.end() || least->get() == wanted) return false;
        drop(least->get());
    }
    return true;
}

void Shelf::put(Conversation c) {
    if (!most) return;
    auto x = std::make_unique<Item>();
    x->id = ++last_id;
    x->worth = clock + double(c.tokens.size());
    x->c = std::move(c);
    const Item* const p = x.get();
    kept.push_back(std::move(x));
    if (!fits(0, p)) drop(p);
}

bool Shelf::move_out(Item& x, int end) {
    const int n = x.size(), to = end >= n - STEP ? n : (end + STEP - 1) / STEP * STEP;
    const size_t bytes = rows.bytes(x.left, to);
    if (!fits(bytes, &x)) return false;
    std::unique_ptr<uint8_t[]> data(new (std::nothrow) uint8_t[bytes]);
    if (!data) return false;
    rows.copy(x.left, to, data.get(), false);
    x.pieces.push_back({x.left, to, std::move(data)});
    x.left = to;
    x.bytes += bytes;
    used += bytes;
    return true;
}

void Shelf::make_room(int end) {
    for (;;) {
        const auto it =
            std::find_if(kept.begin(), kept.end(), [&](auto& x) { return x->left < std::min(end, x->size()); });
        if (it == kept.end()) return;
        Item* const x = it->get();
        if (!move_out(*x, end)) drop(x);
    }
}

bool Shelf::leave_behind(int end) {
    for (;;) {
        const auto it =
            std::find_if(kept.begin(), kept.end(), [&](auto& x) { return x->size() > end && x->left < x->size(); });
        if (it == kept.end()) return true;
        Item& x = **it;
        const size_t more = rows.bytes(x.left, x.size());
        if (bytes() + more > most || (leave > 0 && free_gib() - more / 1073741824. < leave)) return false;
        if (!move_out(x, x.size())) return false;
    }
}

bool Shelf::take(uint64_t id, Conversation& c) {
    const auto it = std::find_if(kept.begin(), kept.end(), [&](auto& x) { return x->id == id; });
    if (it == kept.end()) return false;
    const std::unique_ptr<Item> x = std::move(*it);
    kept.erase(it);
    make_room(x->left);
    for (auto& p : x->pieces) rows.copy(p.from, p.to, p.data.get(), true);
    used -= x->bytes;
    c = std::move(x->c);
    return true;
}

} // namespace tridrake
