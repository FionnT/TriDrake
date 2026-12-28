// Products of quantized weight rows and activation columns, on top of ggml's kernels
#pragma once
#include "ggml-cpu.h"
#include "math/blocks.h"

namespace tridrake {

// a weight matrix in the model file: n inputs per row, rb bytes per row
struct Mat {
    const uint8_t* p = nullptr;
    ggml_type type = GGML_TYPE_F32;
    int n = 0, rows = 0;
    size_t rb = 0;
    ggml_vec_dot_t dot = nullptr;
    int pair = 1;
    bool q8k = false; // takes its inputs in Q8_K; otherwise in Q8_0, or bf16 for bf16
};

// rows of a bf16 matrix times a float vector (already rounded to bf16)
static inline float dot_bf16(const uint8_t* w, const float* x, int n) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    const uint16_t* p = (const uint16_t*) w;
    for (int i = 0; i < n; i += 16) {
        uint16x8_t a = vld1q_u16(p + i), b = vld1q_u16(p + i + 8);
        s[0] = vfmaq_f32(s[0], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16)), vld1q_f32(x + i));
        s[1] = vfmaq_f32(s[1], vreinterpretq_f32_u32(vshll_high_n_u16(a, 16)), vld1q_f32(x + i + 4));
        s[2] = vfmaq_f32(s[2], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vld1q_f32(x + i + 8));
        s[3] = vfmaq_f32(s[3], vreinterpretq_f32_u32(vshll_high_n_u16(b, 16)), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

// Two rows times one column, bit-identical to ggml's two-column kernels: the integer sums are exact and the floats are added in the same order.
static inline void lone_q80(int n, const uint8_t* a, size_t rb, const uint8_t* y, float* out) {
    float32x2_t s = vdup_n_f32(0);
    const uint8_t* b = a + rb;
    for (int i = 0; i < n / 32; ++i, a += 34, b += 34, y += 34) {
        const int8x16_t yl = vld1q_s8((const int8_t*) y + 2), yh = vld1q_s8((const int8_t*) y + 18);
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t*) a + 2), yl),
                                      vld1q_s8((const int8_t*) a + 18), yh),
                        q = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t*) b + 2), yl),
                                      vld1q_s8((const int8_t*) b + 18), yh);
        const int32x4_t t = vpaddq_s32(p, q);
        const float dy = *(const f16*) y;
        const float32x2_t d = {float(*(const f16*) a) * dy, float(*(const f16*) b) * dy};
        s = vfma_f32(s, vcvt_f32_s32(vget_low_s32(vpaddq_s32(t, t))), d);
    }
    vst1_f32(out, s);
}

static inline void lone_q40(int n, const uint8_t* a, size_t rb, const uint8_t* y, float* out) {
    float32x2_t s = vdup_n_f32(0);
    const uint8_t* b = a + rb;
    const uint8x16_t low = vdupq_n_u8(15);
    const int8x16_t eight = vdupq_n_s8(8);
    for (int i = 0; i < n / 32; ++i, a += 18, b += 18, y += 34) {
        const int8x16_t yl = vld1q_s8((const int8_t*) y + 2), yh = vld1q_s8((const int8_t*) y + 18);
        const uint8x16_t u = vld1q_u8(a + 2), v = vld1q_u8(b + 2);
        auto low4 = [&](uint8x16_t x) {
            return vsubq_s8(vreinterpretq_s8_u8(vandq_u8(x, low)), eight);
        };
        auto high4 = [&](uint8x16_t x) {
            return vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(x, 4)), eight);
        };
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low4(u), yl), high4(u), yh),
                        q = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low4(v), yl), high4(v), yh);
        const int32x4_t t = vpaddq_s32(p, q);
        const float dy = *(const f16*) y;
        const float32x2_t d = {float(*(const f16*) a) * dy, float(*(const f16*) b) * dy};
        s = vfma_f32(s, vcvt_f32_s32(vget_low_s32(vpaddq_s32(t, t))), d);
    }
    vst1_f32(out, s);
}

// A row of Q4_1 times one column in Q8_0, with the arguments of ggml's kernels. Theirs wants the column's sums beside it.
static inline void dot_q41(int n, float* out, size_t, const void* row, size_t, const void* column, size_t, int) {
    const uint8_t *a = (const uint8_t*) row, *y = (const uint8_t*) column;
    const uint8x16_t low = vdupq_n_u8(15);
    float32x4_t s = vdupq_n_f32(0); // products in lane 0, sums in lane 1
    for (int i = 0; i < n / 32; ++i, a += 20, y += 34) {
        const int8x16_t yl = vld1q_s8((const int8_t*) y + 2), yh = vld1q_s8((const int8_t*) y + 18);
        const uint8x16_t u = vld1q_u8(a + 4);
        const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(u, low)), yl),
                                      vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), yh),
                        e = vpadalq_s16(vpaddlq_s16(vpaddlq_s8(yl)), vpaddlq_s8(yh)), t = vpaddq_s32(p, e);
        const float32x4_t f = vcvtq_f32_s32(vpaddq_s32(t, t));
        const float dy = *(const f16*) y;
        const float32x4_t d = {float(*(const f16*) a) * dy, float(*(const f16*) (a + 2)) * dy, 0, 0};
        s = vfmaq_f32(s, f, d);
    }
    *out = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1);
}

static inline float lone_q4k(int n, const Q4Kg* a, const Q8K* y) {
    float s = 0;
    const uint8x16_t low = vdupq_n_u8(15);
    for (int i = 0; i < n / 256; ++i, ++a, ++y) {
        uint32_t w[3];
        memcpy(w, a->scales, 12);
        const uint32_t m[2] = {w[1] & 0x3f3f3f3fu, ((w[2] >> 4) & 0x0f0f0f0fu) | (((w[1] >> 6) & 0x03030303u) << 4)},
                       c[2] = {w[0] & 0x3f3f3f3fu, (w[2] & 0x0f0f0f0fu) | (((w[0] >> 6) & 0x03030303u) << 4)};
        const int8_t* sc = (const int8_t*) c;
        const int16x8_t mn = vreinterpretq_s16_u16(vmovl_u8(vld1_u8((const uint8_t*) m))),
                        ys = vpaddq_s16(vld1q_s16(y->sums), vld1q_s16(y->sums + 8));
        const int32_t bias = vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(ys), vget_low_s16(mn)), ys, mn));
        int32x4_t t = vdupq_n_s32(0);
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t u = vld1q_u8(a->q + 32 * j), v = vld1q_u8(a->q + 32 * j + 16);
            const int8_t* q = y->q + 64 * j;
            t = vmlaq_n_s32(t,
                            vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(u, low)), vld1q_s8(q)),
                                      vreinterpretq_s8_u8(vandq_u8(v, low)), vld1q_s8(q + 16)),
                            sc[2 * j]);
            t = vmlaq_n_s32(
                t,
                vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(u, 4)), vld1q_s8(q + 32)),
                          vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), vld1q_s8(q + 48)),
                sc[2 * j + 1]);
        }
        s = __builtin_fmaf(-(float) bias, float(a->dmin) * y->d, s);
        s = __builtin_fmaf((float) vaddvq_s32(t), float(a->d) * y->d, s);
    }
    return s;
}

static inline float lone_q6k(int n, const Q6K* a, const Q8K* y) {
    float s = 0;
    const uint8x16_t low = vdupq_n_u8(15), hi = vdupq_n_u8(0x30);
    for (int i = 0; i < n / 256; ++i, ++a, ++y) {
        const int8x16_t c = vld1q_s8(a->scales);
        const int16x8_t c0 = vmovl_s8(vget_low_s8(c)), c1 = vmovl_high_s8(c), y0 = vld1q_s16(y->sums),
                        y1 = vld1q_s16(y->sums + 8);
        const int32_t bias =
            vaddvq_s32(vmlal_high_s16(vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(y0), vget_low_s16(c0)), y0, c0),
                                                vget_low_s16(y1), vget_low_s16(c1)),
                                      y1, c1));
        int32x4_t t = vdupq_n_s32(0);
        for (int j = 0; j < 2; ++j) {
            const uint8x16_t h0 = vld1q_u8(a->qh + 32 * j), h1 = vld1q_u8(a->qh + 32 * j + 16);
            uint8x16_t l[4];
            for (int k = 0; k < 4; ++k) l[k] = vld1q_u8(a->ql + 64 * j + 16 * k);
            const int8_t *q = y->q + 128 * j, *e = a->scales + 8 * j;
            const uint8x16_t x[8] = {vorrq_u8(vandq_u8(l[0], low), vandq_u8(hi, vshlq_n_u8(h0, 4))),
                                     vorrq_u8(vandq_u8(l[1], low), vandq_u8(hi, vshlq_n_u8(h1, 4))),
                                     vorrq_u8(vandq_u8(l[2], low), vandq_u8(hi, vshlq_n_u8(h0, 2))),
                                     vorrq_u8(vandq_u8(l[3], low), vandq_u8(hi, vshlq_n_u8(h1, 2))),
                                     vorrq_u8(vshrq_n_u8(l[0], 4), vandq_u8(hi, h0)),
                                     vorrq_u8(vshrq_n_u8(l[1], 4), vandq_u8(hi, h1)),
                                     vorrq_u8(vshrq_n_u8(l[2], 4), vandq_u8(hi, vshrq_n_u8(h0, 2))),
                                     vorrq_u8(vshrq_n_u8(l[3], 4), vandq_u8(hi, vshrq_n_u8(h1, 2)))};
            for (int k = 0; k < 8; ++k)
                t = vmlaq_n_s32(t, vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(x[k]), vld1q_s8(q + 16 * k)), e[k]);
        }
        s = __builtin_fmaf((float) (vaddvq_s32(t) - 32 * bias), float(a->d) * y->d, s);
    }
    return s;
}

// out[c*os + r] = row r of w times input column c. Weights stay in L1 across the columns. A row's result is bit-identical whatever rows share its pass.
static inline void mul(const Mat& m, const uint8_t* w, int nr, const uint8_t* const* x, int nc, float* out, int os) {
    if (m.type == GGML_TYPE_BF16) {
        for (int r = 0; r < nr; ++r)
            for (int c = 0; c < nc; ++c) out[c * os + r] = dot_bf16(w + r * m.rb, (const float*) x[c], m.n);
        return;
    }
    for (int r = 0; r < nr; r += 2) {
        const uint8_t *a = w + r * m.rb, *b = a + m.rb;
        if (m.pair != 2) {
            for (int c = 0; c < nc; ++c) {
                m.dot(m.n, out + c * os + r, 0, a, 0, x[c], 0, 1);
                m.dot(m.n, out + c * os + r + 1, 0, b, 0, x[c], 0, 1);
            }
            continue;
        }
        int c = 0;
        for (; c + 1 < nc; c += 2) m.dot(m.n, out + c * os + r, os, a, m.rb, x[c], size_t(x[c + 1] - x[c]), 2);
        if (c == nc) continue;
        float* o = out + c * os + r;
        if (m.type == GGML_TYPE_Q8_0)
            lone_q80(m.n, a, m.rb, x[c], o);
        else if (m.type == GGML_TYPE_Q4_K) {
            o[0] = lone_q4k(m.n, (const Q4Kg*) a, (const Q8K*) x[c]);
            o[1] = lone_q4k(m.n, (const Q4Kg*) b, (const Q8K*) x[c]);
        } else if (m.type == GGML_TYPE_Q6_K) {
            o[0] = lone_q6k(m.n, (const Q6K*) a, (const Q8K*) x[c]);
            o[1] = lone_q6k(m.n, (const Q6K*) b, (const Q8K*) x[c]);
        } else if (m.type == GGML_TYPE_Q4_0) {
            lone_q40(m.n, a, m.rb, x[c], o);
        } else {
            float t[4];
            m.dot(m.n, t, 2, a, m.rb, x[c], 0, 2);
            o[0] = t[0];
            o[1] = t[1];
        }
    }
}

} // namespace tridrake
