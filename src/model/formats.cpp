#include "model/formats.h"
#include "math/tiles.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace tridrake {
namespace {

bool has(const std::string& s, const char* part) {
    return s.find(part) != std::string::npos;
}

// ---- blocks of 32 values

// value = q * scale + least, or q * scale
struct Block {
    int q[32];
    float scale, least;
};

f16 half_at(const uint8_t* p) {
    f16 x;
    memcpy(&x, p, 2);
    return x;
}

// Formats with one scale for 32 numbers. false: `type` is none of them.
bool read_block(ggml_type type, const uint8_t* row, int k, Block& b) {
    b.least = 0;
    auto nibbles = [&](const uint8_t* p) {
        for (int i = 0; i < 16; ++i) {
            b.q[i] = p[i] & 15;
            b.q[i + 16] = p[i] >> 4;
        }
    };
    auto fifth_bits = [&](const uint8_t* p) {
        uint32_t bits;
        memcpy(&bits, p, 4);
        for (int i = 0; i < 32; ++i) b.q[i] |= int(bits >> i & 1) << 4;
    };
    switch (type) {
    case GGML_TYPE_Q4_0:
        row += size_t(k) * 18;
        nibbles(row + 2);
        for (int& q : b.q) q -= 8;
        b.scale = half_at(row);
        return true;
    case GGML_TYPE_Q4_1:
        row += size_t(k) * 20;
        nibbles(row + 4);
        b.scale = half_at(row);
        b.least = half_at(row + 2);
        return true;
    case GGML_TYPE_Q5_0:
        row += size_t(k) * 22;
        nibbles(row + 6);
        fifth_bits(row + 2);
        for (int& q : b.q) q -= 16;
        b.scale = half_at(row);
        return true;
    case GGML_TYPE_Q5_1:
        row += size_t(k) * 24;
        nibbles(row + 8);
        fifth_bits(row + 4);
        b.scale = half_at(row);
        b.least = half_at(row + 2);
        return true;
    case GGML_TYPE_MXFP4: { // a power of two times 0, 0.5, 1, 1.5, 2, 3, 4 or 6
        constexpr int TWICE[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        row += size_t(k) * 17;
        nibbles(row + 1);
        for (int& q : b.q) q = q & 8 ? -TWICE[q & 7] : TWICE[q];
        b.scale = std::ldexp(1.f, int(row[0]) - 128);
        return true;
    }
    case GGML_TYPE_Q2_0: // blocks of 64
        row += size_t(k / 2) * 18;
        for (int i = 0; i < 32; ++i) b.q[i] = (row[2 + (k % 2) * 8 + i / 4] >> (i % 4 * 2) & 3) - 1;
        b.scale = half_at(row);
        return true;
    case GGML_TYPE_Q1_0: // blocks of 128
        row += size_t(k / 4) * 18;
        for (int i = 0; i < 32; ++i) b.q[i] = row[2 + (k % 4) * 4 + i / 8] >> (i % 8) & 1 ? 1 : -1;
        b.scale = half_at(row);
        return true;
    case GGML_TYPE_TQ2_0: // blocks of 256
        row += size_t(k / 8) * 66;
        for (int i = 0; i < 32; ++i) b.q[i] = (row[k % 8 / 4 * 32 + i] >> (k % 4 * 2) & 3) - 1;
        b.scale = half_at(row + 64);
        return true;
    case GGML_TYPE_Q8_0:
        row += size_t(k) * 34;
        for (int i = 0; i < 32; ++i) b.q[i] = (int8_t) row[2 + i];
        b.scale = half_at(row);
        return true;
    default:
        return false;
    }
}

// The largest power of two by which these numbers can be multiplied, and the scale divided, without an error in 8 bits. The NPU's library brings the
// weights of a row to one scale, in 8 bits again, and rounds them: of numbers from -8 to 7 little is left then, and a text read that way is useless.
int room_above(const Block& b) {
    const auto [least, most] = std::minmax_element(b.q, b.q + 32);
    int up = 1;
    for (int next = 2; next <= 64; next *= 2) {
        const float scale = b.scale / next;
        if (*least * next < -128 || *most * next > 127 || (float) (f16) scale != scale) break;
        up = next;
    }
    return up;
}

// 16 or 32 values as whole numbers from -most to most
float nearest(const float* x, int n, int most, int* q) {
    float top = 0;
    for (int i = 0; i < n; ++i) top = std::max(top, std::fabs(x[i]));
    const float scale = (float) (f16) (top / most);
    for (int i = 0; i < n; ++i) q[i] = scale > 0 ? std::clamp((int) std::lround(x[i] / scale), -most, most) : 0;
    return scale;
}

// 32 values as whole numbers from 0 to most
Block between(const float* x, int most) {
    const auto [lo, hi] = std::minmax_element(x, x + 32);
    Block b;
    b.least = (float) (f16) *lo;
    b.scale = (float) (f16) ((*hi - *lo) / most);
    for (int i = 0; i < 32; ++i)
        b.q[i] = b.scale > 0 ? std::clamp((int) std::lround((x[i] - b.least) / b.scale), 0, most) : 0;
    return b;
}

// IQ3 has 8 magnitudes with a sign. In IQ3_S they are 1, 3, 5 ... 15, so 16 numbers that are 2 apart; in IQ3_XXS 4, 12, 20 ... 52 and 62, that is
// 8 apart but for the two largest. x: the 32 values
Block sixteen_numbers(ggml_type type, const uint8_t* row, int k, const float* x) {
    float one, apart = 2;
    if (type == GGML_TYPE_IQ3_XXS) {
        apart = 8;
        row += size_t(k / 8) * 98;
        one = half_at(row) * (0.5f + (row[2 + 64 + k % 8 * 4 + 3] >> 4)) * 0.5f;
    } else {
        row += size_t(k / 8) * 110;
        one = half_at(row) * float(1 + 2 * (row[2 + 64 + 8 + 32 + k % 8 / 2] >> (k % 2 * 4) & 15));
    }
    Block b;
    b.scale = apart * one;
    b.least = -7.5f * b.scale;
    for (int i = 0; i < 32; ++i) b.q[i] = one ? std::clamp((int) std::lround(x[i] / b.scale + 7.5f), 0, 15) : 0;
    return b;
}

// ---- tiles, see math/tiles.h

void put_half(uint8_t* tile, size_t at, float x) {
    const f16 h = (f16) x;
    memcpy(tile + at, &h, 2);
}

// 32 whole numbers of row r: 0 to 63 for 4 to 6 bits, signed for 3 and 8
void put_numbers(ggml_type tile_format, uint8_t* tile, int r, const int* q) {
    for (int i = 0; i < 32; ++i) {
        const int g = i / 4, at = r * 4 + i % 4;
        if (tile_format == GGML_TYPE_Q3_K) {
            tile[g / 4 * 128 + at] |= uint8_t((q[i] & 3) << (2 * (g & 3)));
            tile[256 + at] |= uint8_t((q[i] < 0) << g);
            continue;
        }
        if (tile_format == GGML_TYPE_Q8_0) {
            tile[g * 128 + at] = (uint8_t) (int8_t) q[i];
            continue;
        }
        tile[(g / 2) * 128 + at] |= uint8_t((q[i] & 15) << (4 * (g & 1)));
        if (tile_format == GGML_TYPE_Q5_K) tile[640 + at] |= uint8_t((q[i] >> 4) << g);
        if (tile_format == GGML_TYPE_Q6_K) tile[512 + (g / 4) * 128 + at] |= uint8_t((q[i] >> 4) << (2 * (g & 3)));
    }
}

// row r of a tile, from a block of the file
void put_block(ggml_type tile_format, uint8_t* tile, int r, Block b) {
    if (tile_format == GGML_TYPE_Q8_0) {
        put_half(tile, 1024 + r * 2, b.scale);
    } else if (tile_format == GGML_TYPE_Q3_K) {
        for (int half = 0; half < 2; ++half) put_half(tile, 384 + (half * 32 + r) * 2, b.scale);
    } else { // numbers without a sign
        const int middle = tile_format == GGML_TYPE_Q4_K ? 8 : 16;
        if (*std::min_element(b.q, b.q + 32) < 0) {
            for (int& q : b.q) q += middle;
            b.least -= b.scale * middle;
        }
        put_half(tile, 512 + r * 4, b.scale);
        put_half(tile, 512 + r * 4 + 2, b.least);
    }
    put_numbers(tile_format, tile, r, b.q);
}

// row r of a tile, from values
void put_values(ggml_type tile_format, uint8_t* tile, int r, const float* x) {
    int q[32];
    if (tile_format == GGML_TYPE_Q3_K) { // TQ1_0: a scale times -1, 0 or 1
        const float one = nearest(x, 32, 1, q);
        for (int half = 0; half < 2; ++half) put_half(tile, 384 + (half * 32 + r) * 2, one);
    } else if (tile_format == GGML_TYPE_Q6_K) {
        for (int s = 0; s < 2; ++s) put_half(tile, 768 + (s * 32 + r) * 2, nearest(x + 16 * s, 16, 31, q + 16 * s));
        for (int& i : q) i += 32;
    } else if (tile_format == GGML_TYPE_Q8_0) {
        put_half(tile, 1024 + r * 2, nearest(x, 32, 127, q));
    } else {
        return put_block(tile_format, tile, r, between(x, tile_format == GGML_TYPE_Q4_K ? 15 : 31));
    }
    put_numbers(tile_format, tile, r, q);
}

// The same for the blocks of Q4_0 (18 bytes) and Q4_1 (20), which are most of the files that need this: 16 bytes hold values i and i + 16.
// with_least: a tile with a minimum
void put_four_bits(uint8_t* tile, int r, const uint8_t* block, bool q4_1, bool with_least) {
    const float scale = half_at(block);
    put_half(tile, 512 + r * (with_least ? 4 : 2), scale);
    if (q4_1)
        memcpy(tile + 512 + r * 4 + 2, block + 2, 2);
    else if (with_least)
        put_half(tile, 512 + r * 4 + 2, -8 * scale);
    constexpr uint32_t LOW = 0x0f0f0f0f;
    uint32_t w[4];
    memcpy(w, block + (q4_1 ? 4 : 2), 16);
    const uint32_t out[4] = {(w[0] & LOW) | (w[1] & LOW) << 4, (w[2] & LOW) | (w[3] & LOW) << 4,
                             (w[0] >> 4 & LOW) | (w[1] & ~LOW), (w[2] >> 4 & LOW) | (w[3] & ~LOW)};
    for (int p = 0; p < 4; ++p) memcpy(tile + p * 128 + r * 4, &out[p], 4);
}

bool k_tile(ggml_type t) {
    return t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ||
           t == GGML_TYPE_Q6_K;
}

bool is_iq3(ggml_type t) {
    return t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
}

// The two scales of block j (of 8) in Q4_K, as math/tiles.h rounds them, and its numbers: exactly Q4_1.
void q4k_to_q41(const uint8_t* in, uint8_t* out, int n) {
    for (int b = 0; b < n / 256; ++b, in += 144) {
        const Q4Kg* q = (const Q4Kg*) in;
        for (int j = 0; j < 8; ++j, out += 20) {
            const uint8_t* s = q->scales;
            const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4,
                      mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6) << 4;
            put_half(out, 0, float(q->d) * sc);
            put_half(out, 2, -float(q->dmin) * mn);
            const uint8_t* v = q->q + j / 2 * 32;
            for (int i = 0; i < 16; ++i)
                out[4 + i] = j & 1 ? uint8_t(v[i] >> 4 | (v[i + 16] & 0xf0)) : uint8_t((v[i] & 15) | v[i + 16] << 4);
        }
    }
}

} // namespace

bool supported(ggml_type file) {
    if (file == GGML_TYPE_NVFP4 || file == GGML_TYPE_F8_E4M3) return false;
    return file == GGML_TYPE_F32 || ggml_get_type_traits(file)->to_float;
}

ggml_type working_type(const std::string& name, ggml_type file) {
    if (has(name, "_exps.") || has(name, "per_layer_token_embd.")) return file; // the n-gram table stays on the SSD
    if (has(name, "token_embd."))
        return file == GGML_TYPE_F32 ? GGML_TYPE_F16 : file; // they are read through ggml's functions
    if (has(name, "hc_") && !has(name, "norm")) return GGML_TYPE_Q8_0;
    if (has(name, "indexer.") && has(name, "_proj.")) return GGML_TYPE_BF16;
    if (has(name, "ple_key.") || has(name, "ple_value.")) return GGML_TYPE_BF16;
    if (has(name, "ple_conv1d.") && file == GGML_TYPE_F16) return file;
    if (name == "output.weight" && file == GGML_TYPE_Q6_K) return file;
    static const char* const PRODUCTS[] = {"attn_q.",        "attn_k.",         "attn_v.",      "attn_output.",
                                           "attn_qkv_gate.", "ssm_beta_alpha.", "ssm_out.",     "ffn_gate_shexp.",
                                           "ffn_up_shexp.",  "ffn_down_shexp.", "output.weight"};
    if (std::any_of(std::begin(PRODUCTS), std::end(PRODUCTS), [&](const char* p) { return has(name, p); }))
        return file == GGML_TYPE_Q4_0 || file == GGML_TYPE_Q4_1 ? file
               : file == GGML_TYPE_Q4_K                         ? GGML_TYPE_Q4_1
                                                                : GGML_TYPE_Q8_0;
    return GGML_TYPE_F32;
}

void to_floats(ggml_type from, const uint8_t* in, float* out, int64_t n) {
    if (from == GGML_TYPE_F32)
        memcpy(out, in, n * sizeof(float));
    else
        ggml_get_type_traits(from)->to_float(in, out, n);
}

void convert_rows(ggml_type from, const uint8_t* in, ggml_type to, uint8_t* out, int64_t rows, int n) {
    const size_t rb = ggml_row_size(from, n), ob = ggml_row_size(to, n);
    std::vector<float> x(n);
    for (int64_t r = 0; r < rows; ++r, in += rb, out += ob) {
        if (from == to) {
            memcpy(out, in, ob);
            continue;
        }
        if (from == GGML_TYPE_Q4_K && to == GGML_TYPE_Q4_1) {
            q4k_to_q41(in, out, n);
            continue;
        }
        if (to == GGML_TYPE_Q8_0 && (from == GGML_TYPE_Q4_0 || from == GGML_TYPE_Q5_0 || from == GGML_TYPE_MXFP4)) {
            Block b;
            for (int k = 0; k < n / 32; ++k) {
                read_block(from, in, k, b);
                const int up = room_above(b);
                put_half(out + k * 34, 0, b.scale / up);
                for (int i = 0; i < 32; ++i) out[k * 34 + 2 + i] = (uint8_t) (int8_t) (b.q[i] * up);
            }
            continue;
        }
        to_floats(from, in, x.data(), n);
        if (to == GGML_TYPE_F32)
            memcpy(out, x.data(), n * sizeof(float));
        else
            ggml_quantize_chunk(to, x.data(), out, 0, 1, n, nullptr);
    }
}

ggml_type tile_type(ggml_type file) {
    switch (file) {
    case GGML_TYPE_Q2_K:
        return GGML_TYPE_Q2_K;
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q2_0:
    case GGML_TYPE_Q1_0:
    case GGML_TYPE_TQ1_0:
    case GGML_TYPE_TQ2_0:
        return GGML_TYPE_Q3_K;
    case GGML_TYPE_Q4_0:
        return GGML_TYPE_Q4_0;
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ1_S: // these become larger than in the file: their numbers fit neither tiles of 3 bits nor of 2
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
        return GGML_TYPE_Q4_K;
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_MXFP4:
        return GGML_TYPE_Q5_K;
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ4_XS:
        return GGML_TYPE_Q6_K;
    default:
        return GGML_TYPE_Q8_0;
    }
}

bool tiles_are_exact(ggml_type file) {
    return k_tile(file) || file == GGML_TYPE_Q4_0 || file == GGML_TYPE_Q4_1 || file == GGML_TYPE_Q5_0 ||
           file == GGML_TYPE_Q5_1 || file == GGML_TYPE_MXFP4 || file == GGML_TYPE_Q8_0 || file == GGML_TYPE_Q2_0 ||
           file == GGML_TYPE_Q1_0 || file == GGML_TYPE_TQ1_0 || file == GGML_TYPE_TQ2_0 || file == GGML_TYPE_IQ3_S;
}

void pack_strip(ggml_type file, const uint8_t* rows, size_t rb, int n, uint8_t* out, ggml_type format) {
    const size_t tile = tile_bytes(format);
    if (k_tile(file)) {
        for (int k = 0; k < n / 32; ++k, out += tile) pack_tile(file, rows, rb, k, out);
        return;
    }
    if (file == GGML_TYPE_Q4_0 || file == GGML_TYPE_Q4_1) {
        const bool q4_1 = file == GGML_TYPE_Q4_1;
        for (int k = 0; k < n / 32; ++k, out += tile) {
            memset(out + 512, 0, tile - 512);
            for (int r = 0; r < 32; ++r)
                put_four_bits(out, r, rows + r * rb + k * (q4_1 ? 20 : 18), q4_1, format == GGML_TYPE_Q4_K);
        }
        return;
    }
    memset(out, 0, tile * (n / 32));
    if (tiles_are_exact(file) && file != GGML_TYPE_TQ1_0 && file != GGML_TYPE_IQ3_S) {
        Block b;
        for (int k = 0; k < n / 32; ++k, out += tile)
            for (int r = 0; r < 32; ++r) {
                read_block(file, rows + r * rb, k, b);
                put_block(format, out, r, b);
            }
        return;
    }
    static thread_local std::vector<float> x;
    x.resize(n);
    for (int r = 0; r < 32; ++r) {
        to_floats(file, rows + r * rb, x.data(), n);
        for (int k = 0; k < n / 32; ++k)
            if (is_iq3(file))
                put_block(format, out + k * tile, r, sixteen_numbers(file, rows + r * rb, k, &x[k * 32]));
            else
                put_values(format, out + k * tile, r, &x[k * 32]);
    }
}

} // namespace tridrake
