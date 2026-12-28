#include "model/ngram.h"
#include "model/formats.h"
#include <vector>

namespace tridrake {

void ngram_rows(const Model& M, const int* text, int from, int n, float* out) {
    const size_t count = size_t(n) * NGRAM_ROWS, row = M.ngram.rb;
    std::vector<int64_t> ids(count);
    for (int i = 0; i < n; ++i) ngram_ids([&](int p) { return text[p]; }, from + i, &ids[size_t(i) * NGRAM_ROWS]);
    std::vector<uint8_t> rows(count * row);
    M.ngram_read(ids.data(), count, rows.data());
    for (size_t i = 0; i < count; ++i) to_floats(M.ngram.type, &rows[i * row], out + i * NGRAM_WIDTH, NGRAM_WIDTH);
}

NgramAhead::NgramAhead(const Model& M) : M(M) {
    thread = std::thread([this] {
        for (;;) {
            go.acquire();
            if (quit) return;
            ngram_rows(this->M, text.data(), (int) text.size() - 1, 1, out);
            done.release();
        }
    });
}

NgramAhead::~NgramAhead() {
    wait();
    quit = true;
    go.release();
    thread.join();
}

void NgramAhead::start(std::vector<int> t, float* to) {
    wait();
    text = std::move(t);
    out = to;
    busy = true;
    go.release();
}

void NgramAhead::wait() {
    if (busy) done.acquire();
    busy = false;
}

} // namespace tridrake
