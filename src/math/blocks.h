// ggml's block formats: float rows to Q8_0, Q8_K and bf16
#pragma once
#include "ggml.h"
#include "math/neon.h"

namespace tridrake {

// bytes of one Q8_0 block (a 16-bit scale, 32 values) and one Q8_K block (a float scale, 256 values, 16 sums)
constexpr int Q80_BYTES = 34, Q8K_BYTES = 292;

// one block of 32: int8 values and the unrounded scale of x*w (scaling x later only changes the scale)
static inline float q8_block(const float* x, const float* w, int8_t* q) {
    float32x4_t v[8], m = vdupq_n_f32(0);
    for (int j = 0; j < 8; ++j) {
        v[j] = vld1q_f32(x + 4 * j);
        if (w) v[j] = vmulq_f32(v[j], vld1q_f32(w + 4 * j));
        m = vmaxq_f32(m, vabsq_f32(v[j]));
    }
    const float d = vmaxvq_f32(m) / 127.f, id = d ? 1.f / d : 0.f;
    int16x8_t h[4];
    for (int j = 0; j < 4; ++j)
        h[j] = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * j], id))),
                            vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2 * j + 1], id))));
    vst1q_s8(q, vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1])));
    vst1q_s8(q + 16, vcombine_s8(vmovn_s16(h[2]), vmovn_s16(h[3])));
    return d;
}

static inline void q80(const float* x, uint8_t* y, int n) {
    for (int b = 0; b < n / 32; ++b) {
        f16 d = (f16) q8_block(x + 32 * b, nullptr, (int8_t*) (y + 34 * b + 2));
        memcpy(y + 34 * b, &d, 2);
    }
}

// 256 floats to ggml's Q8_K block: float scale, 256 int8, 16 sums of 16
static inline void q8k(const float* x, uint8_t* y) {
    float32x4_t mx = vdupq_n_f32(-INFINITY), mn = vdupq_n_f32(INFINITY);
    for (int i = 0; i < 256; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        mx = vmaxq_f32(mx, v);
        mn = vminq_f32(mn, v);
    }
    const float hi = vmaxvq_f32(mx), lo = vminvq_f32(mn), am = hi > -lo ? hi : lo;
    if (am == 0) {
        memset(y, 0, 292);
        return;
    }
    const float is = -127.f / am, d = 1 / is;
    memcpy(y, &d, 4);
    int8_t* q = (int8_t*) (y + 4);
    int16_t* bs = (int16_t*) (y + 260);
    const int32x4_t cap = vdupq_n_s32(127);
    for (int j = 0; j < 16; ++j) {
        int32x4_t v[4];
        for (int k = 0; k < 4; ++k)
            v[k] = vminq_s32(cap, vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 16 * j + 4 * k), is)));
        int8x16_t b = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(v[0]), vmovn_s32(v[1]))),
                                  vmovn_s16(vcombine_s16(vmovn_s32(v[2]), vmovn_s32(v[3]))));
        vst1q_s8(q + 16 * j, b);
        bs[j] = vaddlvq_s8(b);
    }
}

static inline void to_bf16_precision(float* x, int n) {
    for (int i = 0; i < n; ++i) x[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(x[i]));
}

struct Q6K {
    uint8_t ql[128], qh[64];
    int8_t scales[16];
    f16 d;
};

struct Q8K {
    float d;
    int8_t q[256];
    int16_t sums[16];
}; // laid out like ggml's blocks

struct Q4Kg {
    f16 d, dmin;
    uint8_t scales[12];
    uint8_t q[128];
};

struct Q3K {
    uint8_t high[32], q[64], scales[12];
    f16 d;
};

struct Q2K {
    uint8_t scales[16], q[64];
    f16 d, dmin;
};

static_assert(sizeof(Q3K) == 110 && sizeof(Q2K) == 84);
static_assert(sizeof(Q4Kg) == 144 && sizeof(Q6K) == 210 && sizeof(Q8K) == Q8K_BYTES);

} // namespace tridrake
