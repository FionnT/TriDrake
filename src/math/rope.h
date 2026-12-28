// Rotary positions
#pragma once
#include "math/neon.h"
#include "model/pictures.h"

namespace tridrake {

// first 64 of n dimensions rotated in pairs (i, i+32), angles built by repeated multiplication as in ggml
template <int H> struct RopeN {
    float c[H], s[H];

    void set(int pos) {
        float th = (float) pos;
        const float k = powf(1e7f, -2.0f / (2 * H));
        for (int i = 0; i < H; ++i) {
            c[i] = cosf(th);
            s[i] = sinf(th);
            th *= k;
        }
    }

    // Pieces of pictures have three positions. The angles take turns: time, row, column, time, ...
    void set(const Axes& at) {
        if (at.plain()) return set(at.time);
        float th[3] = {(float) at.time, (float) at.row, (float) at.column};
        const float k = powf(1e7f, -2.0f / (2 * H));
        for (int i = 0; i < H; ++i) {
            c[i] = cosf(th[i % 3]);
            s[i] = sinf(th[i % 3]);
            for (float& t : th) t *= k;
        }
    }

    void apply(float* x) const {
        for (int i = 0; i < H; ++i) {
            const float a = x[i], b = x[i + H];
            x[i] = a * c[i] - b * s[i];
            x[i + H] = a * s[i] + b * c[i];
        }
    }
};

using Rope = RopeN<32>;

} // namespace tridrake
