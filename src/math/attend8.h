// Attention arithmetic on keys and values stored in 8 bits (Q8_0: blocks of 32 values with a 16-bit scale), with the query in 16 bits.
//
// "Store in 8, calculate in 16": with an 8-bit query the error of a score is as large as that of the stored key; with 16 bits it vanishes
// next to it. Arm's dot product instruction takes 8-bit factors, so the query is split: q = 256 * hi + lo. Both sums are exact integers.
#pragma once
#include "math/blocks.h"

namespace tridrake {

constexpr int ATTEND_DIM = 256;                           // values per row
constexpr int ATTEND_BYTES = ATTEND_DIM / 32 * Q80_BYTES; // 272

struct Query16 {
    alignas(64) int8_t hi[ATTEND_DIM], lo[ATTEND_DIM];
    float step; // of the 16-bit values

    void set(const float* q) {
        float32x4_t m = vdupq_n_f32(0);
        for (int i = 0; i < ATTEND_DIM; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(q + i)));
        step = vmaxvq_f32(m) / 32639; // the largest value whose upper half still fits: 127 * 256 + 127
        const float inv = step ? 1 / step : 0;
        for (int i = 0; i < ATTEND_DIM; i += 8) {
            const int16x8_t x = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(q + i), inv))),
                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(q + i + 4), inv))));
            const int16x8_t h = vshrq_n_s16(vaddq_s16(x, vdupq_n_s16(128)), 8);
            vst1_s8(hi + i, vmovn_s16(h));
            vst1_s8(lo + i, vmovn_s16(vsubq_s16(x, vshlq_n_s16(h, 8))));
        }
    }
};

// query times one stored row
static inline float dot_row8(const uint8_t* row, const Query16& q) {
    float32x4_t s = vdupq_n_f32(0);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int b = 0; b < ATTEND_DIM / 32; b += 4, row += 4 * Q80_BYTES) {
        int32x4_t t[4];
        for (int i = 0; i < 4; ++i) {
            const int8_t *k = (const int8_t*) row + i * Q80_BYTES + 2, *h = q.hi + (b + i) * 32,
                         *l = q.lo + (b + i) * 32;
            const int8x16_t k0 = vld1q_s8(k), k1 = vld1q_s8(k + 16);
            const int32x4_t sh = vdotq_s32(vdotq_s32(zero, k0, vld1q_s8(h)), k1, vld1q_s8(h + 16)),
                            sl = vdotq_s32(vdotq_s32(zero, k0, vld1q_s8(l)), k1, vld1q_s8(l + 16));
            t[i] = vaddq_s32(vshlq_n_s32(sh, 8), sl);
        }
        float16x4_t d = vld1_dup_f16((const f16*) row);
        d = vld1_lane_f16((const f16*) (row + Q80_BYTES), d, 1);
        d = vld1_lane_f16((const f16*) (row + 2 * Q80_BYTES), d, 2);
        d = vld1_lane_f16((const f16*) (row + 3 * Q80_BYTES), d, 3);
        s = vfmaq_f32(s, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]))), vcvt_f32_f16(d));
    }
    return vaddvq_f32(s) * q.step;
}

// out += w * one stored row
static inline void add_row8(const uint8_t* row, float w, float* out) {
    for (int b = 0; b < ATTEND_DIM / 32; ++b, row += Q80_BYTES) {
        const float32x4_t a = vdupq_n_f32(w * float(*(const f16*) row));
        for (int i = 0; i < 32; i += 16, out += 16) {
            const int8x16_t x = vld1q_s8((const int8_t*) row + 2 + i);
            const int16x8_t lo = vmovl_s8(vget_low_s8(x)), hi = vmovl_high_s8(x);
            vst1q_f32(out, vfmaq_f32(vld1q_f32(out), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), a));
            vst1q_f32(out + 4, vfmaq_f32(vld1q_f32(out + 4), vcvtq_f32_s32(vmovl_high_s16(lo)), a));
            vst1q_f32(out + 8, vfmaq_f32(vld1q_f32(out + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), a));
            vst1q_f32(out + 12, vfmaq_f32(vld1q_f32(out + 12), vcvtq_f32_s32(vmovl_high_s16(hi)), a));
        }
    }
}

// a stored row back to floats
static inline void row8_to_float(const uint8_t* row, float* out, int n = ATTEND_DIM) {
    for (int i = 0; i < n; ++i)
        out[i] =
            float(*(const f16*) (row + i / 32 * Q80_BYTES)) * ((const int8_t*) row)[i / 32 * Q80_BYTES + 2 + i % 32];
}

} // namespace tridrake
