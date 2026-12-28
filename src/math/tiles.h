// Expert weights in the NPU's own layout, so the CPU can read the copy that sits in NPU memory (htp-repack.cpp in ggml-hexagon describes it).
// A tile covers 32 rows and 32 inputs. Inputs are grouped by four, the grouping Arm's dot product wants: 128 bytes hold one group of four inputs for all 32 rows
// (4-bit parts: low half of each byte = group 2p, high half = group 2p+1). Scales are per tile and row, as fp16.
//
// Q4_0: the same without a minimum, which is -8 times the scale there. That saves a tenth of the memory and of the reading.
// In pairs: the GPU reads lines of 128 bytes, and a tile of Q4_0 is four and a half. So where the NPU need not read them, two neighbouring tiles lie
// together: the numbers of both, then the scales of both.
// Q3_K: [2][128] with four groups in a byte, [128] whose bit g says that group g is 4 less, and scales [2][32] for 16 inputs each.
// Q2_K: the same [2][128], then [2][32] bytes with scale and minimum for 16 inputs, 4 bits each, and 8 of the numbers that these are multiplied
// with. Those belong to 8 tiles, that is 256 inputs: tile k of them has the scale's for rows 8k and up, tile 4 + k the minimum's, with its sign.
#pragma once
#include "math/matmul.h"

namespace tridrake {

struct Tiles {
    const uint8_t* p = nullptr;
    ggml_type type = GGML_TYPE_COUNT;
    int kt = 0;
    size_t bytes = 0, strip = 0;
    bool pairs = false;

    explicit operator bool() const { return p; }
}; // kt = tiles along the inputs, strip = bytes of 32 rows

static inline size_t tile_bytes(ggml_type t) {
    return t == GGML_TYPE_Q4_K   ? 640
           : t == GGML_TYPE_Q4_0 ? 576
           : t == GGML_TYPE_Q5_K ? 768
           : t == GGML_TYPE_Q6_K ? 896
           : t == GGML_TYPE_Q8_0 ? 1088
           : t == GGML_TYPE_Q3_K ? 512
           : t == GGML_TYPE_Q2_K ? 336
                                 : 0;
}

static inline Tiles make_tiles(const void* p, ggml_type t, int inputs) {
    Tiles x;
    x.p = (const uint8_t*) p;
    x.type = t;
    x.kt = inputs / 32;
    x.bytes = tile_bytes(t);
    x.strip = x.bytes * x.kt;
    return x;
}

// tiles of Q4_0 one after the other become pairs; an even number of them
static inline void pair_up(uint8_t* t, int tiles) {
    for (int k = 0; k < tiles; k += 2, t += 1152) {
        uint8_t scales[64];
        memcpy(scales, t + 512, 64);
        memmove(t + 512, t + 576, 512);
        memcpy(t + 1024, scales, 64); // those of the second tile are in their place
    }
}

// 32 rows (one strip) times nc Q8_K columns: out[c*32 + row]
template <int TYPE, bool PAIRS = false>
static inline void mul_strip(const uint8_t* strip, int kt, const uint8_t* const* x, int nc, float* out) {
    constexpr bool q6 = TYPE == GGML_TYPE_Q6_K, q5 = TYPE == GGML_TYPE_Q5_K, zero = TYPE == GGML_TYPE_Q4_0;
    constexpr size_t TB = q6 ? 896 : q5 ? 768 : zero ? 576 : 640;
    const uint8x16_t low = vdupq_n_u8(15), two = vdupq_n_u8(0x30), b16 = vdupq_n_u8(16);
    float32x4_t acc1[8];
    for (auto& a : acc1) a = vdupq_n_f32(0);
    if (nc > 1) memset(out, 0, size_t(nc) * 128);
    for (int k = 0; k < kt; ++k) {
        const uint8_t* const w = PAIRS ? strip + size_t(k / 2) * 2 * TB + (k & 1) * 512 : strip + size_t(k) * TB;
        const uint8_t* const scales = PAIRS ? strip + size_t(k / 2) * 2 * TB + 1024 + (k & 1) * 64 : w + 512;
        int8x16_t v[8][8];
        if (nc > 1)
            for (int g = 0; g < 8; g += 2)
                for (int r = 0; r < 8; ++r) {
                    const uint8x16_t b = vld1q_u8(w + g * 64 + r * 16);
                    uint8x16_t lo = vandq_u8(b, low), hi = vshrq_n_u8(b, 4);
                    if (q5) {
                        const uint8x16_t t = vld1q_u8(w + 640 + r * 16);
                        lo = vorrq_u8(lo, vandq_u8(vtstq_u8(t, vdupq_n_u8(uint8_t(1 << g))), b16));
                        hi = vorrq_u8(hi, vandq_u8(vtstq_u8(t, vdupq_n_u8(uint8_t(2 << g))), b16));
                    }
                    if (q6) {
                        const uint8x16_t t = vld1q_u8(w + 512 + (g >> 2) * 128 + r * 16);
                        lo = vorrq_u8(lo, vandq_u8(g & 2 ? t : vshlq_n_u8(t, 4), two));
                        hi = vorrq_u8(hi, vandq_u8(g & 2 ? vshrq_n_u8(t, 2) : vshlq_n_u8(t, 2), two));
                    }
                    v[g][r] = vreinterpretq_s8_u8(lo);
                    v[g + 1][r] = vreinterpretq_s8_u8(hi);
                }
        float32x4_t s0[8], s1[8];
        if (q6)
            for (int r = 0; r < 8; r += 2) {
                const float16x8_t a = vld1q_f16((const f16*) (w + 768) + r * 4),
                                  b = vld1q_f16((const f16*) (w + 832) + r * 4);
                s0[r] = vcvt_f32_f16(vget_low_f16(a));
                s0[r + 1] = vcvt_high_f32_f16(a);
                s1[r] = vcvt_f32_f16(vget_low_f16(b));
                s1[r + 1] = vcvt_high_f32_f16(b);
            }
        else if (zero)
            for (int r = 0; r < 8; r += 2) {
                const float16x8_t a = vld1q_f16((const f16*) scales + r * 4);
                s0[r] = vcvt_f32_f16(vget_low_f16(a));
                s0[r + 1] = vcvt_high_f32_f16(a);
                s1[r] = vmulq_n_f32(s0[r], -8);
                s1[r + 1] = vmulq_n_f32(s0[r + 1], -8);
            }
        else
            for (int r = 0; r < 8; r += 2) {
                const float16x8x2_t a = vld2q_f16((const f16*) (w + 512) + r * 8);
                s0[r] = vcvt_f32_f16(vget_low_f16(a.val[0]));
                s0[r + 1] = vcvt_high_f32_f16(a.val[0]);
                s1[r] = vcvt_f32_f16(vget_low_f16(a.val[1]));
                s1[r + 1] = vcvt_high_f32_f16(a.val[1]);
            }
        for (int c = 0; c < nc; ++c) {
            const uint8_t* y = x[c] + size_t(k >> 3) * 292;
            const int j = k & 7;
            const float d = *(const float*) y;
            const int8_t* q = (const int8_t*) y + 4 + j * 32;
            const int16_t* bs = (const int16_t*) (y + 260) + 2 * j;
            const int8x16_t q0 = vld1q_s8(q), q1 = vld1q_s8(q + 16);
            int32x4_t a[8], b[8];
            for (int r = 0; r < 8; ++r) a[r] = b[r] = vdupq_n_s32(0);
            if (nc > 1)
                for (int r = 0; r < 8; ++r) {
                    a[r] = vdotq_laneq_s32(a[r], v[0][r], q0, 0);
                    a[r] = vdotq_laneq_s32(a[r], v[1][r], q0, 1);
                    a[r] = vdotq_laneq_s32(a[r], v[2][r], q0, 2);
                    a[r] = vdotq_laneq_s32(a[r], v[3][r], q0, 3);
                    b[r] = vdotq_laneq_s32(b[r], v[4][r], q1, 0);
                    b[r] = vdotq_laneq_s32(b[r], v[5][r], q1, 1);
                    b[r] = vdotq_laneq_s32(b[r], v[6][r], q1, 2);
                    b[r] = vdotq_laneq_s32(b[r], v[7][r], q1, 3);
                }
            else {
                auto group = [&](int g, int32x4_t* t, int32x4_t e0, int32x4_t e1) {
                    const int8x16_t x0 = vreinterpretq_s8_s32(e0), x1 = vreinterpretq_s8_s32(e1);
                    for (int r = 0; r < 8; ++r) {
                        const uint8x16_t m = vld1q_u8(w + g * 64 + r * 16);
                        uint8x16_t lo = vandq_u8(m, low), hi = vshrq_n_u8(m, 4);
                        if (q5) {
                            const uint8x16_t u = vld1q_u8(w + 640 + r * 16);
                            lo = vorrq_u8(lo, vandq_u8(vtstq_u8(u, vdupq_n_u8(uint8_t(1 << g))), b16));
                            hi = vorrq_u8(hi, vandq_u8(vtstq_u8(u, vdupq_n_u8(uint8_t(2 << g))), b16));
                        }
                        if (q6) {
                            const uint8x16_t u = vld1q_u8(w + 512 + (g >> 2) * 128 + r * 16);
                            lo = vorrq_u8(lo, vandq_u8(g & 2 ? u : vshlq_n_u8(u, 4), two));
                            hi = vorrq_u8(hi, vandq_u8(g & 2 ? vshrq_n_u8(u, 2) : vshlq_n_u8(u, 2), two));
                        }
                        t[r] = vdotq_s32(vdotq_s32(t[r], vreinterpretq_s8_u8(lo), x0), vreinterpretq_s8_u8(hi), x1);
                    }
                };
                const int32x4_t w0 = vreinterpretq_s32_s8(q0), w1 = vreinterpretq_s32_s8(q1);
                group(0, a, vdupq_laneq_s32(w0, 0), vdupq_laneq_s32(w0, 1));
                group(2, a, vdupq_laneq_s32(w0, 2), vdupq_laneq_s32(w0, 3));
                group(4, b, vdupq_laneq_s32(w1, 0), vdupq_laneq_s32(w1, 1));
                group(6, b, vdupq_laneq_s32(w1, 2), vdupq_laneq_s32(w1, 3));
            }
            float* o = out + c * 32;
            const float32x4_t D = vdupq_n_f32(d);
            if (q6) {
                const int32x4_t z0 = vdupq_n_s32(32 * bs[0]), z1 = vdupq_n_s32(32 * bs[1]);
                for (int r = 0; r < 8; ++r) {
                    const float32x4_t f = nc > 1 ? vld1q_f32(o + r * 4) : acc1[r],
                                      g = vfmaq_f32(
                                          vfmaq_f32(f, vmulq_f32(vcvtq_f32_s32(vsubq_s32(a[r], z0)), D), s0[r]),
                                          vmulq_f32(vcvtq_f32_s32(vsubq_s32(b[r], z1)), D), s1[r]);
                    if (nc > 1)
                        vst1q_f32(o + r * 4, g);
                    else
                        acc1[r] = g;
                }
            } else {
                const float32x4_t z = vdupq_n_f32(d * float(bs[0] + bs[1]));
                for (int r = 0; r < 8; ++r) {
                    const float32x4_t f = nc > 1 ? vld1q_f32(o + r * 4) : acc1[r],
                                      g = vfmaq_f32(
                                          vfmaq_f32(f, vmulq_f32(vcvtq_f32_s32(vaddq_s32(a[r], b[r])), D), s0[r]), z,
                                          s1[r]);
                    if (nc > 1)
                        vst1q_f32(o + r * 4, g);
                    else
                        acc1[r] = g;
                }
            }
        }
    }
    if (nc == 1)
        for (int r = 0; r < 8; ++r) vst1q_f32(out + r * 4, acc1[r]);
}

// the same for tiles of 8 bits: whole bytes, one scale per row
static inline void mul_strip8(const uint8_t* w, int kt, const uint8_t* const* x, int nc, float* out) {
    memset(out, 0, size_t(nc) * 128);
    for (int k = 0; k < kt; ++k, w += 1088) {
        int8x16_t v[8][8];
        for (int g = 0; g < 8; ++g)
            for (int r = 0; r < 8; ++r) v[g][r] = vld1q_s8((const int8_t*) w + g * 128 + r * 16);
        float32x4_t s[8];
        for (int r = 0; r < 8; r += 2) {
            const float16x8_t a = vld1q_f16((const f16*) (w + 1024) + r * 4);
            s[r] = vcvt_f32_f16(vget_low_f16(a));
            s[r + 1] = vcvt_high_f32_f16(a);
        }
        for (int c = 0; c < nc; ++c) {
            const uint8_t* y = x[c] + size_t(k >> 3) * 292;
            const float d = *(const float*) y;
            const int8_t* q = (const int8_t*) y + 4 + (k & 7) * 32;
            const int8x16_t q0 = vld1q_s8(q), q1 = vld1q_s8(q + 16);
            for (int r = 0; r < 8; ++r) {
                int32x4_t a = vdotq_laneq_s32(vdupq_n_s32(0), v[0][r], q0, 0);
                a = vdotq_laneq_s32(a, v[1][r], q0, 1);
                a = vdotq_laneq_s32(a, v[2][r], q0, 2);
                a = vdotq_laneq_s32(a, v[3][r], q0, 3);
                a = vdotq_laneq_s32(a, v[4][r], q1, 0);
                a = vdotq_laneq_s32(a, v[5][r], q1, 1);
                a = vdotq_laneq_s32(a, v[6][r], q1, 2);
                a = vdotq_laneq_s32(a, v[7][r], q1, 3);
                float* o = out + c * 32 + r * 4;
                vst1q_f32(o, vfmaq_f32(vld1q_f32(o), vmulq_n_f32(vcvtq_f32_s32(a), d), s[r]));
            }
        }
    }
}

// 16 rows of group G in tiles of 2 or 3 bits. four: the byte with this group and three others; minus: which are 4 less
template <bool THREE, int G> static inline int8x16_t small_numbers(uint8x16_t four, uint8x16_t minus) {
    if constexpr (G % 4 != 0) four = vshrq_n_u8(four, 2 * (G % 4));
    if constexpr (THREE)
        four = vsliq_n_u8(four, vtstq_u8(minus, vdupq_n_u8(uint8_t(1 << G))), 2);
    else if constexpr (G % 4 != 3)
        four = vandq_u8(four, vdupq_n_u8(3));
    return vreinterpretq_s8_u8(four);
}

// 32 rows of groups 4 HALF to 4 HALF + 3, times 16 inputs of nc columns: sums[column][8]
template <bool THREE, int HALF>
static inline void mul_small_half(const uint8_t* w, const int8x16_t* x, int nc, int32x4_t (*sums)[8]) {
    for (int r = 0; r < 8; ++r) {
        const uint8x16_t four = vld1q_u8(w + HALF * 128 + r * 16), minus = THREE ? vld1q_u8(w + 256 + r * 16) : four;
        const int8x16_t v0 = small_numbers<THREE, HALF * 4>(four, minus),
                        v1 = small_numbers<THREE, HALF * 4 + 1>(four, minus),
                        v2 = small_numbers<THREE, HALF * 4 + 2>(four, minus),
                        v3 = small_numbers<THREE, HALF * 4 + 3>(four, minus);
        for (int c = 0; c < nc; ++c) {
            int32x4_t s = vdotq_laneq_s32(vdupq_n_s32(0), v0, x[c], 0);
            s = vdotq_laneq_s32(s, v1, x[c], 1);
            s = vdotq_laneq_s32(s, v2, x[c], 2);
            sums[c][r] = vdotq_laneq_s32(s, v3, x[c], 3);
        }
    }
}

// 32 numbers in half precision
static inline void wide_halves(const uint8_t* p, float32x4_t* to) {
    for (int r = 0; r < 8; r += 2) {
        const float16x8_t a = vld1q_f16((const f16*) p + r * 4);
        to[r] = vcvt_f32_f16(vget_low_f16(a));
        to[r + 1] = vcvt_high_f32_f16(a);
    }
}

// mul_strip for tiles of 2 and 3 bits
template <bool THREE>
static inline void mul_strip_small(const uint8_t* w, int kt, const uint8_t* const* x, int nc, float* out) {
    constexpr size_t TB = THREE ? 512 : 336;
    constexpr int MOST = 8; // columns at a time
    for (; nc > MOST; nc -= MOST, x += MOST, out += MOST * 32) mul_strip_small<THREE>(w, kt, x, MOST, out);
    float32x4_t acc[MOST][8], scale[8], least[8];
    for (int c = 0; c < nc; ++c)
        for (auto& a : acc[c]) a = vdupq_n_f32(0);
    for (int k = 0; k < kt; ++k, w += TB) {
        int8x16_t x0[MOST], x1[MOST];
        int32x4_t a[MOST][8], b[MOST][8];
        for (int c = 0; c < nc; ++c) {
            const int8_t* q = (const int8_t*) x[c] + size_t(k >> 3) * Q8K_BYTES + 4 + (k & 7) * 32;
            x0[c] = vld1q_s8(q);
            x1[c] = vld1q_s8(q + 16);
        }
        mul_small_half<THREE, 0>(w, x0, nc, a);
        mul_small_half<THREE, 1>(w, x1, nc, b);
        if constexpr (THREE) {
            wide_halves(w + 384, scale);
            wide_halves(w + 448, least); // here the scales of the second half
            for (int c = 0; c < nc; ++c) {
                const float d = *(const float*) (x[c] + size_t(k >> 3) * Q8K_BYTES);
                for (int r = 0; r < 8; ++r)
                    acc[c][r] = vfmaq_f32(vfmaq_f32(acc[c][r], vmulq_n_f32(vcvtq_f32_s32(a[c][r]), d), scale[r]),
                                          vmulq_n_f32(vcvtq_f32_s32(b[c][r]), d), least[r]);
            }
        } else {
            if (k % 8 == 0) {
                uint8_t together[128];
                for (int t = 0; t < 8; ++t) memcpy(together + t * 16, w + t * TB + 320, 16);
                wide_halves(together, scale);
                wide_halves(together + 64, least);
            }
            // [row]: scales and minimums of both halves
            int16x8_t s0[4], s1[4], m0[4], m1[4];
            for (int r = 0; r < 2; ++r) {
                const uint8x16_t p = vld1q_u8(w + 256 + r * 16), q = vld1q_u8(w + 288 + r * 16), low = vdupq_n_u8(15);
                auto wide = [&](uint8x16_t v, int16x8_t* to) {
                    to[r * 2] = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
                    to[r * 2 + 1] = vreinterpretq_s16_u16(vmovl_high_u8(v));
                };
                wide(vandq_u8(p, low), s0);
                wide(vandq_u8(q, low), s1);
                wide(vshrq_n_u8(p, 4), m0);
                wide(vshrq_n_u8(q, 4), m1);
            }
            for (int c = 0; c < nc; ++c) {
                const uint8_t* y = x[c] + size_t(k >> 3) * Q8K_BYTES;
                const float d = *(const float*) y;
                const int16_t* bs = (const int16_t*) (y + 260) + 2 * (k & 7);
                for (int r = 0; r < 4; ++r) {
                    // sums of 16 products of at most 3 * 127 fit into 16 bits
                    const int16x8_t p = vcombine_s16(vmovn_s32(a[c][r * 2]), vmovn_s32(a[c][r * 2 + 1])),
                                    q = vcombine_s16(vmovn_s32(b[c][r * 2]), vmovn_s32(b[c][r * 2 + 1]));
                    const int32x4_t lo = vmlal_s16(vmull_s16(vget_low_s16(p), vget_low_s16(s0[r])), vget_low_s16(q),
                                                   vget_low_s16(s1[r])),
                                    hi = vmlal_high_s16(vmull_high_s16(p, s0[r]), q, s1[r]),
                                    lo2 = vmlal_n_s16(vmull_n_s16(vget_low_s16(m0[r]), bs[0]), vget_low_s16(m1[r]),
                                                      bs[1]),
                                    hi2 = vmlal_high_n_s16(vmull_high_n_s16(m0[r], bs[0]), m1[r], bs[1]);
                    auto add = [&](int at, int32x4_t v, int32x4_t m) {
                        acc[c][at] = vfmaq_f32(vfmaq_f32(acc[c][at], vmulq_n_f32(vcvtq_f32_s32(v), d), scale[at]),
                                               vmulq_n_f32(vcvtq_f32_s32(m), d), least[at]);
                    };
                    add(r * 2, lo, lo2);
                    add(r * 2 + 1, hi, hi2);
                }
            }
        }
    }
    for (int c = 0; c < nc; ++c)
        for (int r = 0; r < 8; ++r) vst1q_f32(out + c * 32 + r * 4, acc[c][r]);
}

static inline void mul(const Tiles& t, size_t strip, const uint8_t* const* x, int nc, float* out) {
    const uint8_t* w = t.p + strip * t.strip;
    if (t.type == GGML_TYPE_Q4_K)
        mul_strip<GGML_TYPE_Q4_K>(w, t.kt, x, nc, out);
    else if (t.type == GGML_TYPE_Q4_0)
        t.pairs ? mul_strip<GGML_TYPE_Q4_0, true>(w, t.kt, x, nc, out) : mul_strip<GGML_TYPE_Q4_0>(w, t.kt, x, nc, out);
    else if (t.type == GGML_TYPE_Q5_K)
        mul_strip<GGML_TYPE_Q5_K>(w, t.kt, x, nc, out);
    else if (t.type == GGML_TYPE_Q6_K)
        mul_strip<GGML_TYPE_Q6_K>(w, t.kt, x, nc, out);
    else if (t.type == GGML_TYPE_Q3_K)
        mul_strip_small<true>(w, t.kt, x, nc, out);
    else if (t.type == GGML_TYPE_Q2_K)
        mul_strip_small<false>(w, t.kt, x, nc, out);
    else
        mul_strip8(w, t.kt, x, nc, out);
}

// the same as pack_tile, for K-quants of 2 and 3 bits
static inline void pack_small_tile(ggml_type type, const uint8_t* rows, size_t rb, int k, uint8_t* t) {
    const bool three = type == GGML_TYPE_Q3_K;
    const int j = k & 7;
    for (int r = 0; r < 32; ++r) {
        const uint8_t *b = rows + r * rb + size_t(k >> 3) * (three ? sizeof(Q3K) : sizeof(Q2K)),
                      *q = (three ? ((const Q3K*) b)->q : ((const Q2K*) b)->q) + j / 4 * 32;
        uint8_t v[32];
        for (int i = 0; i < 32; ++i) v[i] = q[i] >> (2 * (j & 3)) & 3;
        for (int half = 0; half < 2; ++half)
            for (int i = 0; i < 4; ++i) {
                const uint8_t* u = v + half * 16 + i;
                t[half * 128 + r * 4 + i] = uint8_t(u[0] | u[4] << 2 | u[8] << 4 | u[12] << 6);
            }
        if (three) {
            const Q3K* y = (const Q3K*) b;
            for (int i = 0; i < 4; ++i) {
                uint8_t minus = 0;
                for (int g = 0; g < 8; ++g) minus |= uint8_t((~y->high[g * 4 + i] >> j & 1) << g);
                t[256 + r * 4 + i] = minus;
            }
            for (int half = 0; half < 2; ++half) {
                const int s = j * 2 + half, low = s < 8 ? y->scales[s] & 15 : y->scales[s - 8] >> 4,
                          high = y->scales[8 + s % 4] >> (2 * (s / 4)) & 3;
                ((f16*) (t + 384))[half * 32 + r] = (f16) (float(y->d) * ((low | high << 4) - 32));
            }
        } else {
            const Q2K* y = (const Q2K*) b;
            for (int half = 0; half < 2; ++half) t[256 + half * 32 + r] = y->scales[j * 2 + half];
            if (r / 8 == j % 4) ((f16*) (t + 320))[r % 8] = j < 4 ? y->d : (f16) -y->dmin;
        }
    }
}

// packing of one tile from the file's rows: 32 rows starting at `rows` (row stride rb), inputs [32k, 32k+32)
static inline void pack_tile(ggml_type type, const uint8_t* rows, size_t rb, int k, uint8_t* t) {
    if (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K) return pack_small_tile(type, rows, rb, k, t);
    memset(t, 0, tile_bytes(type));
    const int j = k & 7;
    auto half = [](float f) {
        return (f16) f;
    };
    for (int r = 0; r < 32; ++r) {
        const uint8_t* b = rows + r * rb +
                           size_t(k >> 3) * (type == GGML_TYPE_Q4_K   ? 144
                                             : type == GGML_TYPE_Q5_K ? 176
                                                                      : 210);
        uint8_t v[32];
        if (type == GGML_TYPE_Q6_K) {
            const Q6K* q = (const Q6K*) b;
            for (int i = 0; i < 32; ++i) {
                const int c = j / 4, g = j % 4, l = q->ql[c * 64 + (g & 1) * 32 + i], h = q->qh[c * 32 + i];
                v[i] = uint8_t((g & 2 ? l >> 4 : l & 15) | (h >> (2 * g) & 3) << 4);
            }
            for (int s = 0; s < 2; ++s) ((f16*) (t + 768))[s * 32 + r] = half(float(q->d) * q->scales[j * 2 + s]);
        } else {
            const Q4Kg* q = (const Q4Kg*) b;
            const uint8_t *s = q->scales, *qs = type == GGML_TYPE_Q5_K ? b + 48 : q->q, *qh = b + 16;
            const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4,
                      mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6) << 4;
            for (int i = 0; i < 32; ++i) {
                const int a = qs[j / 2 * 32 + i];
                v[i] = uint8_t(j & 1 ? a >> 4 : a & 15);
                if (type == GGML_TYPE_Q5_K) v[i] |= (qh[i] >> j & 1) << 4;
            }
            ((f16*) (t + 512))[2 * r] = half(float(q->d) * sc);
            ((f16*) (t + 512))[2 * r + 1] = half(-float(q->dmin) * mn);
        }
        for (int i = 0; i < 32; ++i) {
            const int g = i / 4, o = r * 4 + i % 4;
            t[(g / 2) * 128 + o] |= (v[i] & 15) << (4 * (g & 1));
            if (type == GGML_TYPE_Q5_K) t[640 + o] |= (v[i] >> 4) << g;
            if (type == GGML_TYPE_Q6_K) t[512 + (g / 4) * 128 + o] |= (v[i] >> 4) << (2 * (g & 3));
        }
    }
}

} // namespace tridrake
