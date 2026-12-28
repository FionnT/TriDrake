#include "math/matmul.h"
#include "math/rope.h"
#include "math/tiles.h"
#include "test.h"
#include <algorithm>

using namespace tridrake;

static std::vector<float> noise(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t x = seed;
    for (float& f : v) {
        x = x * 1664525 + 1013904223;
        f = float(int32_t(x)) * 1e-9f; // -2.1 .. 2.1
    }
    return v;
}

static double error(const float* a, const float* b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) {
        d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        s += double(b[i]) * b[i];
    }
    return std::sqrt(d / (s + 1e-30));
}

// a quantized weight matrix made from random numbers, with ggml's kernel
struct Weights {
    std::vector<uint8_t> data;
    Mat m;

    Weights(ggml_type type, int inputs, int rows) {
        ggml_cpu_init();
        const auto w = noise(size_t(inputs) * rows, 5);
        m.type = type;
        m.n = inputs;
        m.rows = rows;
        m.rb = ggml_row_size(type, inputs);
        data.resize(m.rb * rows);
        ggml_quantize_chunk(type, w.data(), data.data(), 0, rows, inputs, nullptr);
        const auto* t = ggml_get_type_traits_cpu(type);
        m.dot = t->vec_dot;
        m.pair = (int) t->nrows;
        if (type == GGML_TYPE_Q4_1) {
            m.dot = dot_q41;
            m.pair = 1;
        }
        m.p = data.data();
    }
};

// `columns` random activation vectors in the block format that goes with the weights
struct Activations {
    std::vector<uint8_t> data;
    std::vector<const uint8_t*> x;

    Activations(ggml_type weights, int inputs, int columns) {
        const bool q80_format = weights == GGML_TYPE_Q8_0 || weights == GGML_TYPE_Q4_0 || weights == GGML_TYPE_Q4_1;
        const size_t bytes = q80_format ? size_t(inputs) / 32 * Q80_BYTES : size_t(inputs) / 256 * Q8K_BYTES;
        const auto v = noise(size_t(inputs) * columns, 11);
        data.resize(bytes * columns);
        for (int c = 0; c < columns; ++c) {
            uint8_t* o = &data[c * bytes];
            const float* in = &v[size_t(c) * inputs];
            if (q80_format)
                q80(in, o, inputs);
            else
                for (int b = 0; b < inputs / 256; ++b) q8k(in + b * 256, o + b * Q8K_BYTES);
            x.push_back(o);
        }
    }
};

TEST(exp_is_close) {
    for (float x = -80; x < 80; x += 0.37f) {
        const float y = vgetq_lane_f32(vexp(vdupq_n_f32(x)), 0);
        CHECK(std::fabs(y / std::exp(x) - 1) < 1e-5f);
    }
    CHECK(vgetq_lane_f32(vexp(vdupq_n_f32(-INFINITY)), 0) == 0);
}

TEST(q80_blocks_round_trip) {
    const auto x = noise(256, 3);
    uint8_t q[8 * Q80_BYTES];
    q80(x.data(), q, 256);
    for (int i = 0; i < 256; ++i) {
        f16 d;
        memcpy(&d, q + i / 32 * Q80_BYTES, 2);
        const float y = float(d) * ((int8_t*) q)[i / 32 * Q80_BYTES + 2 + i % 32];
        CHECK(std::fabs(y - x[i]) <= 0.51f * float(d) + 1e-3f);
    }
}

TEST(q8k_block_has_the_right_sums) {
    const auto x = noise(256, 9);
    uint8_t q[Q8K_BYTES];
    q8k(x.data(), q);
    const Q8K* b = (const Q8K*) q;
    for (int j = 0; j < 16; ++j) {
        int s = 0;
        for (int i = 0; i < 16; ++i) s += b->q[j * 16 + i];
        CHECK(s == b->sums[j]);
    }
}

// the rule drafting rests on: a row's result does not depend on how many columns share the call
TEST(products_do_not_depend_on_the_number_of_columns) {
    for (ggml_type type :
         {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1}) {
        Weights w(type, 512, 32);
        Activations a(type, 512, 7);
        float alone[7][32], together[7][32];
        for (int c = 0; c < 7; ++c) mul(w.m, w.m.p, 32, &a.x[c], 1, alone[c], 32);
        for (int n = 1; n <= 7; ++n) {
            mul(w.m, w.m.p, 32, a.x.data(), n, together[0], 32);
            CHECK(!memcmp(alone, together, size_t(n) * 32 * sizeof(float)));
        }
    }
}

TEST(npu_tiles_give_the_same_products_as_the_file) {
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        Weights w(type, 512, 64);
        Activations a(type, 512, 5);
        Tiles t = make_tiles(nullptr, type, 512);
        std::vector<uint8_t> packed(t.strip * 2);
        for (int s = 0; s < 2; ++s)
            for (int k = 0; k < t.kt; ++k)
                pack_tile(type, w.m.p + size_t(s) * 32 * w.m.rb, w.m.rb, k, &packed[s * t.strip + k * t.bytes]);
        t.p = packed.data();
        for (int s = 0; s < 2; ++s) {
            float file[5][32], tiles[5][32], one[32];
            mul(w.m, w.m.p + size_t(s) * 32 * w.m.rb, 32, a.x.data(), 5, file[0], 32);
            mul(t, s, a.x.data(), 5, tiles[0]);
            CHECK(error(tiles[0], file[0], 5 * 32) < 2e-3);
            for (int c = 0; c < 5; ++c) {
                mul(t, s, &a.x[c], 1, one);
                CHECK(!memcmp(one, tiles[c], sizeof one));
            }
        }
    }
}

TEST(rope_keeps_lengths_and_relative_angles) {
    auto a = noise(64, 1), b = noise(64, 2), c = a, d = b;
    const float before = dotf(a.data(), b.data(), 64);
    Rope p, q;
    p.set(1000);
    q.set(1000);
    p.apply(a.data());
    q.apply(b.data());
    CHECK(std::fabs(dotf(a.data(), b.data(), 64) - before) < 1e-3f * std::fabs(before) + 1e-3f);
    p.set(7);
    q.set(3);
    p.apply(c.data());
    q.apply(d.data());
    auto e = noise(64, 1), f = noise(64, 2);
    p.set(1007);
    q.set(1003);
    p.apply(e.data());
    q.apply(f.data());
    CHECK(std::fabs(dotf(c.data(), d.data(), 64) - dotf(e.data(), f.data(), 64)) < 1e-2f);
}
