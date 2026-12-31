#include "math/tiles.h"
#include "model/formats.h"
#include "test.h"
#include <algorithm>
#include <cmath>
#include <vector>

using namespace tridrake;

static std::vector<float> noise(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t x = seed;
    for (float& f : v) {
        x = x * 1664525 + 1013904223;
        f = float(int32_t(x)) * 1e-11f; // like weights: -0.021 .. 0.021
    }
    return v;
}

static double error(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        s += double(b[i]) * b[i];
    }
    return std::sqrt(d / (s + 1e-30));
}

// 32 rows in a format, and their values
struct Rows {
    static constexpr int N = 512;
    std::vector<uint8_t> data;
    std::vector<float> values;
    size_t rb;

    explicit Rows(ggml_type type) : values(32 * N), rb(ggml_row_size(type, N)) {
        const auto w = noise(32 * N, 5);
        const std::vector<float> matter(N, 1.f);
        data.resize(rb * 32);
        ggml_quantize_chunk(type, w.data(), data.data(), 0, 32, N, matter.data());
        read(type, data.data(), values);
    }

    static void read(ggml_type type, const uint8_t* from, std::vector<float>& to) {
        to_floats(type, from, to.data(), to.size());
    }
};

// The values in a strip of tiles. Not optimized: the loop vectorizer of clang 22.1.3 gets this function wrong, for tiles of 3 bits.
[[clang::optnone]] static std::vector<float> unpack(ggml_type type, const uint8_t* t) {
    std::vector<float> v(32 * Rows::N);
    auto half = [&](size_t at) {
        f16 h;
        memcpy(&h, t + at, 2);
        return float(h);
    };
    for (int k = 0; k < Rows::N / 32; ++k, t += tile_bytes(type))
        for (int r = 0; r < 32; ++r)
            for (int i = 0; i < 32; ++i) {
                const int g = i / 4, at = r * 4 + i % 4;
                float& x = v[r * Rows::N + k * 32 + i];
                if (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K) {
                    const int low = t[g / 4 * 128 + at] >> (2 * (g & 3)) & 3;
                    if (type == GGML_TYPE_Q3_K) {
                        x = float(low - (t[256 + at] >> g & 1) * 4) * half(384 + (i / 16 * 32 + r) * 2);
                        continue;
                    }
                    const uint8_t* first = t - k % 8 * 336; // of the 8 tiles that share the numbers below
                    f16 d, m;
                    memcpy(&d, first + r / 8 * 336 + 320 + r % 8 * 2, 2);
                    memcpy(&m, first + (4 + r / 8) * 336 + 320 + r % 8 * 2, 2);
                    const int s = t[256 + i / 16 * 32 + r];
                    x = float(d) * float(s & 15) * float(low) + float(m) * float(s >> 4);
                    continue;
                }
                if (type == GGML_TYPE_Q8_0) {
                    x = float((int8_t) t[g * 128 + at]) * half(1024 + r * 2);
                    continue;
                }
                int q = t[g / 2 * 128 + at] >> (4 * (g & 1)) & 15;
                if (type == GGML_TYPE_Q5_K) q |= (t[640 + at] >> g & 1) << 4;
                if (type == GGML_TYPE_Q6_K)
                    x = (float(q | (t[512 + g / 4 * 128 + at] >> (2 * (g & 3)) & 3) << 4) - 32) *
                        half(768 + (i / 16 * 32 + r) * 2);
                else if (type == GGML_TYPE_Q4_0)
                    x = float(q - 8) * half(512 + r * 2);
                else
                    x = float(q) * half(512 + r * 4) + half(512 + r * 4 + 2);
            }
    return v;
}

static const ggml_type ALL[] = {
    GGML_TYPE_F32,     GGML_TYPE_F16,     GGML_TYPE_BF16,   GGML_TYPE_Q8_0,  GGML_TYPE_Q6_K,
    GGML_TYPE_Q5_K,    GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1,   GGML_TYPE_Q4_K,  GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,    GGML_TYPE_IQ4_NL,  GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_Q3_K,
    GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K,   GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_0,    GGML_TYPE_Q1_0,   GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0};

TEST(every_format_becomes_tiles) {
    ggml_cpu_init();
    for (ggml_type type : ALL) {
        ggml_quantize_init(type);
        const Rows w(type);
        const ggml_type format = tile_type(type);
        std::vector<uint8_t> tiles(tile_bytes(format) * (Rows::N / 32));
        pack_strip(type, w.data.data(), w.rb, Rows::N, tiles.data());
        const double e = error(unpack(format, tiles.data()), w.values);
        const bool fine = tiles_are_exact(type) ? e < 1e-3 : e < 0.06;
        if (!fine) printf("  %s: error %.5f\n", ggml_type_name(type), e);
        CHECK(fine);
    }
}

// If other matrices of a file have a minimum, those of Q4_0 become tiles with one too, and the GPU's lie in pairs. The CPU computes the same with all.
TEST(q4_0_with_and_without_a_minimum_and_in_pairs) {
    const Rows w(GGML_TYPE_Q4_0);
    const auto in = noise(Rows::N, 11);
    std::vector<uint8_t> q(Rows::N / 256 * Q8K_BYTES);
    for (int b = 0; b < Rows::N / 256; ++b) q8k(&in[b * 256], &q[b * Q8K_BYTES]);
    const uint8_t* const x[] = {q.data(), q.data()};
    std::vector<float> got[3];
    for (int k = 0; k < 3; ++k) {
        Tiles t = make_tiles(nullptr, k == 1 ? GGML_TYPE_Q4_K : GGML_TYPE_Q4_0, Rows::N);
        std::vector<uint8_t> tiles(t.strip);
        pack_strip(GGML_TYPE_Q4_0, w.data.data(), w.rb, Rows::N, tiles.data(), t.type);
        CHECK(error(unpack(t.type, tiles.data()), w.values) < 1e-3);
        if (k == 2) {
            pair_up(tiles.data(), t.kt);
            t.pairs = true;
        }
        t.p = tiles.data();
        got[k].resize(3 * 32);
        mul(t, 0, x, 1, got[k].data());
        mul(t, 0, x, 2, got[k].data() + 32);
    }
    for (int k = 1; k < 3; ++k) CHECK(!memcmp(got[0].data(), got[k].data(), got[0].size() * sizeof(float)));
}

TEST(tiles_of_every_size_multiply_as_their_values) {
    for (ggml_type type : {GGML_TYPE_Q4_0, GGML_TYPE_Q5_1, GGML_TYPE_MXFP4, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K,
                           GGML_TYPE_Q2_0, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0}) {
        const Rows w(type);
        Tiles t = make_tiles(nullptr, tile_type(type), Rows::N);
        std::vector<uint8_t> tiles(t.strip);
        pack_strip(type, w.data.data(), w.rb, Rows::N, tiles.data());
        t.p = tiles.data();
        const auto values = unpack(t.type, t.p);
        const auto in = noise(3 * Rows::N, 11);
        std::vector<uint8_t> q(3 * Rows::N / 256 * Q8K_BYTES);
        const uint8_t* x[3];
        std::vector<float> want(3 * 32), got(3 * 32), one(3 * 32);
        for (int c = 0; c < 3; ++c) {
            uint8_t* o = &q[c * Rows::N / 256 * Q8K_BYTES];
            for (int b = 0; b < Rows::N / 256; ++b) q8k(&in[c * Rows::N + b * 256], o + b * Q8K_BYTES);
            x[c] = o;
            for (int r = 0; r < 32; ++r)
                for (int i = 0; i < Rows::N; ++i) {
                    const Q8K& b = ((const Q8K*) o)[i / 256];
                    want[c * 32 + r] += values[r * Rows::N + i] * b.d * b.q[i % 256];
                }
        }
        mul(t, 0, x, 3, got.data());
        for (int c = 0; c < 3; ++c) mul(t, 0, x + c, 1, &one[c * 32]);
        CHECK(error(got, want) < 1e-4);
        CHECK(got == one); // drafting rests on this
    }
}

TEST(converted_rows_keep_their_values) {
    for (ggml_type type : ALL)
        for (const char* name : {"blk.3.attn_q.weight", "blk.0.hc_attn_up.weight", "blk.3.indexer.q_proj.weight",
                                 "blk.0.ffn_gate_inp.weight", "output.weight"}) {
            const Rows w(type);
            const ggml_type to = working_type(name, type);
            std::vector<uint8_t> out(ggml_row_size(to, Rows::N) * 32);
            convert_rows(type, w.data.data(), to, out.data(), 32, Rows::N);
            std::vector<float> values(w.values.size());
            Rows::read(to, out.data(), values);
            const double e = error(values, w.values);
            const bool exact = to == type || to == GGML_TYPE_F32 || to == GGML_TYPE_Q4_1 ||
                               (to == GGML_TYPE_Q8_0 && (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_MXFP4));
            const bool fine = exact ? e < 1e-3 : e < 0.006;
            if (!fine) printf("  %s from %s to %s: error %.5f\n", name, ggml_type_name(type), ggml_type_name(to), e);
            CHECK(fine);
        }
}

// The NPU reads hyper-connections in 8 bits. Numbers from -8 to 7 are exact there too, but its sums then keep too few digits (model/formats.cpp).
TEST(small_numbers_are_spread_over_all_eight_bits) {
    auto widened = [](float scale, int first) { // 32 numbers of 4 bits, `first` and then one more each time, up to 7
        uint8_t in[18], out[34];
        const f16 s = (f16) scale;
        memcpy(in, &s, 2);
        auto number = [&](int i) {
            return first + i % (8 - first);
        };
        for (int i = 0; i < 16; ++i) in[2 + i] = uint8_t((number(i) + 8) | (number(i + 16) + 8) << 4);
        convert_rows(GGML_TYPE_Q4_0, in, GGML_TYPE_Q8_0, out, 1, 32);
        f16 to;
        memcpy(&to, out, 2);
        for (int i = 0; i < 32; ++i) CHECK((float) to * (int8_t) out[2 + i] == (float) s * number(i));
        return int((float) s / (float) to);
    };
    CHECK(widened(0.01f, -8) == 16);
    CHECK(widened(-0.01f, -8) == 16);
    CHECK(widened(0.01f, 6) == 16);
    CHECK(widened(0x1p-24f, -8) == 1); // there is no smaller scale
    CHECK(widened(0x1p-22f, -8) == 4);
}

TEST(formats_without_a_way_to_floats_are_refused) {
    for (ggml_type type : ALL) CHECK(supported(type));
    for (ggml_type type :
         {GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3, GGML_TYPE_I8, GGML_TYPE_I32, GGML_TYPE_F64, GGML_TYPE_Q8_K})
        CHECK(!supported(type));
}

// It is read from the SSD, and in F32 it would take 41 GB of memory after a conversion.
TEST(the_ngram_table_is_never_converted) {
    for (ggml_type type : ALL) CHECK(working_type("per_layer_token_embd.weight", type) == type);
    CHECK(working_type("token_embd.weight", GGML_TYPE_F32) == GGML_TYPE_F16);
}

// Unsloth's UD-Q4_K_XL, for which all of this was written, must be used as it is.
TEST(the_usual_file_needs_no_conversion) {
    const std::pair<const char*, ggml_type> usual[] = {{"blk.0.attn_qkv_gate.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.ssm_out.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.ssm_beta_alpha.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.ssm_conv1d.weight", GGML_TYPE_F32},
                                                       {"blk.0.ssm_dt.bias", GGML_TYPE_F32},
                                                       {"blk.0.ssm_a", GGML_TYPE_F32},
                                                       {"blk.0.hc_attn_norm.weight", GGML_TYPE_F32},
                                                       {"blk.0.hc_ffn_down_inject.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.hc_ffn_up.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.ffn_gate_inp.weight", GGML_TYPE_F32},
                                                       {"blk.0.ffn_gate_inp_shexp.weight", GGML_TYPE_F32},
                                                       {"blk.0.ffn_down_shexp.weight", GGML_TYPE_Q8_0},
                                                       {"blk.0.ffn_down_exps.weight", GGML_TYPE_Q6_K},
                                                       {"blk.0.ffn_gate_exps.weight", GGML_TYPE_Q4_K},
                                                       {"blk.1.ple_key.weight", GGML_TYPE_BF16},
                                                       {"blk.1.ple_conv1d.weight", GGML_TYPE_F16},
                                                       {"blk.1.ple_norm_key.weight", GGML_TYPE_F32},
                                                       {"blk.3.attn_output.weight", GGML_TYPE_Q8_0},
                                                       {"blk.3.attn_q_norm.weight", GGML_TYPE_F32},
                                                       {"blk.3.indexer.k_proj.weight", GGML_TYPE_BF16},
                                                       {"blk.3.indexer.k_norm.weight", GGML_TYPE_F32},
                                                       {"output_hc_norm.weight", GGML_TYPE_F32},
                                                       {"output_hc_down.weight", GGML_TYPE_Q8_0},
                                                       {"output.weight", GGML_TYPE_Q6_K},
                                                       {"token_embd.weight", GGML_TYPE_IQ4_NL},
                                                       {"per_layer_token_embd.weight", GGML_TYPE_IQ4_NL}};
    for (const auto& [name, type] : usual) CHECK(working_type(name, type) == type);
}
