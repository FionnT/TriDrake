// NEON helpers. exp is the polynomial ggml uses, so results track llama.cpp closely.
#pragma once
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tridrake {

typedef __fp16 f16;

static inline float32x4_t vexp(float32x4_t x) {
    const float32x4_t r = vdupq_n_f32(0x1.8p23f), z = vfmaq_f32(r, x, vdupq_n_f32(0x1.715476p+0f)), n = vsubq_f32(z, r);
    const float32x4_t b = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
    const uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const float32x4_t k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1))));
    const uint32x4_t c = vcagtq_f32(n, vdupq_n_f32(126));
    const float32x4_t u = vmulq_f32(b, b);
    const float32x4_t j =
        vfmaq_f32(vmulq_f32(vdupq_n_f32(0x1.ffffecp-1f), b),
                  vfmaq_f32(vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b),
                            vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b), u),
                  u);
    if (!vpaddd_u64(vreinterpretq_u64_u32(c))) return vfmaq_f32(k, j, k);
    const uint32x4_t d = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x82000000));
    const float32x4_t s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f000000))),
                      s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    return vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192)), vmulq_f32(s1, s1),
                     vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)));
}

static inline float32x4_t vsigmoid(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1);
    return vdivq_f32(one, vaddq_f32(one, vexp(vnegq_f32(x))));
}

static inline float32x4_t vsilu(float32x4_t x) {
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1), vexp(vnegq_f32(x))));
}

static inline float sigmoid1(float x) {
    return 1.f / (1.f + std::exp(-x));
}

static inline float dotf(const float* a, const float* b, int n) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int i = 0; i < n; i += 16)
        for (int k = 0; k < 4; ++k) s[k] = vfmaq_f32(s[k], vld1q_f32(a + i + 4 * k), vld1q_f32(b + i + 4 * k));
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

static inline float dot16(const f16* a, const f16* b, int n) {
    float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int i = 0; i < n; i += 16) {
        const float16x8_t A = vld1q_f16(a + i), B = vld1q_f16(a + i + 8), C = vld1q_f16(b + i),
                          D = vld1q_f16(b + i + 8);
        s[0] = vfmlalq_low_f16(s[0], A, C);
        s[1] = vfmlalq_high_f16(s[1], A, C);
        s[2] = vfmlalq_low_f16(s[2], B, D);
        s[3] = vfmlalq_high_f16(s[3], B, D);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
}

static inline void to_f16(const float* x, f16* y, int n) {
    for (int i = 0; i < n; i += 8)
        vst1q_f16(y + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(x + i)), vcvt_f16_f32(vld1q_f32(x + i + 4))));
}

static inline float rms_scale(const float* x, int n, float eps) {
    return 1.f / std::sqrt(dotf(x, x, n) / n + eps);
}

} // namespace tridrake
