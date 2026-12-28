#include "run/place.h"
#include <cstring>

namespace tridrake {

static constexpr size_t CHANNELS = 8192; // of the convolutions

// the last `count` positions before n of a ring [position % RING][CHANNELS], to `rows` or back
template <class Ring, class Rows> static void recent(Ring* ring, int n, int count, Rows* rows, bool back) {
    for (int k = 0; k < count; ++k) {
        auto* a = ring + size_t((n - count + k) & (Engine::RING - 1)) * CHANNELS;
        auto* b = rows + size_t(k) * CHANNELS;
        if (back)
            memcpy(a, b, CHANNELS * sizeof(float));
        else
            memcpy(b, a, CHANNELS * sizeof(float));
    }
}

template <class T> static std::vector<T> copy_of(const Buffer<T>& b) {
    return {b.p, b.p + b.n};
}

template <class T> static void put_back(const std::vector<T>& v, Buffer<T>& b) {
    memcpy(b.p, v.data(), v.size() * sizeof(T));
}

Place::Place(Engine& e, const Drafter* d, bool scores)
    : n(e.n), delta(copy_of(e.delta_state)), conv(size_t(Engine::N_DELTA) * LOOK_BACK * CHANNELS),
      ngram(LOOK_BACK * CHANNELS), index_raw(copy_of(e.index_raw)), next(e.next[0]), nextv(e.nextv[0]) {
    for (int l = 0; l < N_LAYER; ++l)
        if (!is_sparse(l))
            recent(e.conv_ring + size_t(l) * Engine::RING * CHANNELS, n, LOOK_BACK,
                   &conv[size_t(l - l / 4) * LOOK_BACK * CHANNELS], false);
    recent(e.ngram_ring.p, n, LOOK_BACK, ngram.data(), false);
    if (scores) logits.assign(e.logits.p, e.logits.p + N_VOCAB);
    if (!d) return;
    K = copy_of(d->K);
    V = copy_of(d->V);
    have = d->have;
    extra = d->extra_ids.size();
}

void Place::restore(Engine& e, Drafter* d) const {
    const std::vector<int> text(e.history.begin(), e.history.begin() + n);
    e.taken(text.data(), n);
    put_back(delta, e.delta_state);
    put_back(index_raw, e.index_raw);
    for (int l = 0; l < N_LAYER; ++l)
        if (!is_sparse(l))
            recent(e.conv_ring + size_t(l) * Engine::RING * CHANNELS, n, LOOK_BACK,
                   const_cast<float*>(&conv[size_t(l - l / 4) * LOOK_BACK * CHANNELS]), true);
    recent(e.ngram_ring.p, n, LOOK_BACK, const_cast<float*>(ngram.data()), true);
    if (!logits.empty()) put_back(logits, e.logits);
    e.next[0] = next;
    e.nextv[0] = nextv;
    if (!d) return;
    put_back(K, d->K);
    put_back(V, d->V);
    d->rewind(have, extra);
}

size_t Place::bytes() const {
    return (delta.size() + conv.size() + ngram.size() + index_raw.size() + logits.size()) * sizeof(float) +
           (K.size() + V.size()) * sizeof(f16);
}

} // namespace tridrake
