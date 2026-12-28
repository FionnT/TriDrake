// Gated DeltaNet: 30 of the 40 layers. A 128 x 128 matrix per head remembers the text; every token first fades it, then corrects it.
#include "cpu/engine.h"

namespace tridrake {

// row j of the matrix of head h in DeltaNet layer g: the update of accepted token r of the last speculative pass
inline void Engine::catch_up(float* s, int g, int h, int j, int r) const {
    const float* k = pend_key[side ^ 1] + (size_t(g) * 8 + r) * 16 * DIM + (h % 16) * DIM;
    const float a = pend_decay[side ^ 1][(size_t(g) * 8 + r) * STATE_HEADS + h],
                d = pend_delta[side ^ 1][((size_t(g) * 8 + r) * STATE_HEADS + h) * DIM + j];
    for (int i = 0; i < DIM; i += 4)
        vst1q_f32(s + i, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(s + i), a), vld1q_f32(k + i), d));
}

void Engine::deltanet(Me& me, int l) {
    const Layer& y = M.L[l];
    const int g = l - l / 4;
    float* rg = conv_ring + size_t(l) * RING * 8192;
    const uint8_t* x[MAX_ROWS];
    for (int r = 0; r < R; ++r) x[r] = mixed_q80 + r * 34 * 64;
    team.stage(
        me, T_QKV, 772,
        [&](int u) {
            if (u >= 768) {
                const int b = (u - 768) * 16;
                mul(y.beta_alpha, y.beta_alpha.p + size_t(b) * y.beta_alpha.rb, 16, x, R, beta_alpha + b, 64);
                return;
            }
            const int ch = u * 16, h = u / 8;
            float o[MAX_ROWS * 16];
            mul(y.qkv_gate, y.qkv_gate.p + size_t(ch) * y.qkv_gate.rb, 16, x, R, o, 16);
            for (int r = 0; r < R; ++r)
                memcpy(ch < 8192 ? rg + size_t((pos + r) & (RING - 1)) * 8192 + ch : gate_z + r * 4096 + ch - 8192,
                       o + r * 16, 64);
            if (block_done[h].fetch_add(1, std::memory_order_acq_rel) != 7) return;
            block_done[h].store(0, std::memory_order_relaxed);
            if (h >= 64) {
                for (int r = 0; r < R; ++r) {
                    float* z = gate_z + r * 4096 + (h - 64) * DIM;
                    for (int i = 0; i < DIM; i += 4) vst1q_f32(z + i, vsigmoid(vld1q_f32(z + i)));
                }
                return;
            }
            const int c0 = h * DIM;
            for (int r = 0; r < R; ++r) {
                float* o = qkv + r * 8192 + c0;
                const float* s[4];
                for (int k = 0; k < 4; ++k) s[k] = rg + size_t((pos + r - 3 + k) & (RING - 1)) * 8192 + c0;
                float32x4_t e = vdupq_n_f32(0);
                for (int i = 0; i < DIM; i += 4) {
                    float32x4_t a = vmulq_f32(vld1q_f32(s[0] + i), vld1q_f32(&y.conv[c0 + i]));
                    for (int k = 1; k < 4; ++k)
                        a = vfmaq_f32(a, vld1q_f32(s[k] + i), vld1q_f32(&y.conv[k * 8192 + c0 + i]));
                    a = vsilu(a);
                    e = vfmaq_f32(e, a, a);
                    vst1q_f32(o + i, a);
                }
                if (h < 32) {
                    const float f = 1.f / std::sqrt(vaddvq_f32(e) / DIM + NORM_EPS / DIM) / std::sqrt((float) DIM);
                    for (int i = 0; i < DIM; i += 4) vst1q_f32(o + i, vmulq_n_f32(vld1q_f32(o + i), f));
                }
            }
        },
        [&] {
            for (int r = 0; r < R; ++r)
                for (int h = 0; h < STATE_HEADS; ++h) {
                    beta[r][h] = sigmoid1(beta_alpha[r * 64 + h]);
                    const float a = beta_alpha[r * 64 + 32 + h] + y.delta_bias[h];
                    decay[r][h] = std::exp((a > 20 ? a : std::log1p(std::exp(a))) * y.log_decay[h]);
                }
            if (tap) {
                tap("beta_sigmoid", l, beta[0], STATE_HEADS);
                tap("qconv", l, qkv.p, 8192);
            }
            if (speculative)
                for (int r = 0; r < R; ++r) {
                    memcpy(pend_key[side] + (size_t(g) * 8 + r) * 16 * DIM, qkv + r * 8192 + 2048, 16 * DIM * 4);
                    memcpy(pend_decay[side] + (size_t(g) * 8 + r) * STATE_HEADS, decay[r], STATE_HEADS * 4);
                }
        });
    team.stage(
        me, T_GDN, 128,
        [&](int u) {
            const int h = u / 4, j0 = (u % 4) * 32;
            float* st = delta_state + ((size_t(g) * STATE_HEADS + h) * DIM) * DIM;
            const float isq = 1.f / std::sqrt((float) DIM);
            for (int j = j0; j < j0 + 32; ++j) {
                float* s = st + j * DIM;
                float tmp[DIM];
                for (int r = 0; r < n_pending; ++r) catch_up(s, g, h, j, r);
                if (speculative) {
                    memcpy(tmp, s, sizeof tmp);
                    s = tmp;
                }
                for (int r = 0; r < R; ++r) {
                    const float *q = qkv + r * 8192 + (h % 16) * DIM, *k = q + 2048,
                                *v = qkv + r * 8192 + 4096 + h * DIM;
                    const float a = decay[r][h];
                    float32x4_t t[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
                    for (int i = 0; i < DIM; i += 16)
                        for (int m = 0; m < 4; ++m) {
                            float32x4_t w = vmulq_n_f32(vld1q_f32(s + i + 4 * m), a);
                            vst1q_f32(s + i + 4 * m, w);
                            t[m] = vfmaq_f32(t[m], w, vld1q_f32(k + i + 4 * m));
                        }
                    const float d =
                        (v[j] - vaddvq_f32(vaddq_f32(vaddq_f32(t[0], t[1]), vaddq_f32(t[2], t[3])))) * beta[r][h];
                    for (auto& w : t) w = vdupq_n_f32(0);
                    for (int i = 0; i < DIM; i += 16)
                        for (int m = 0; m < 4; ++m) {
                            float32x4_t w = vfmaq_n_f32(vld1q_f32(s + i + 4 * m), vld1q_f32(k + i + 4 * m), d);
                            vst1q_f32(s + i + 4 * m, w);
                            t[m] = vfmaq_f32(t[m], w, vld1q_f32(q + i + 4 * m));
                        }
                    sq[r * 8192 + h * DIM + j] =
                        vaddvq_f32(vaddq_f32(vaddq_f32(t[0], t[1]), vaddq_f32(t[2], t[3]))) * isq;
                    if (speculative) pend_delta[side][((size_t(g) * 8 + r) * STATE_HEADS + h) * DIM + j] = d;
                }
            }
            if (block_done[h].fetch_add(1, std::memory_order_acq_rel) != 3) return;
            block_done[h].store(0, std::memory_order_relaxed);
            for (int r = 0; r < R; ++r) {
                float* o = sq + r * 8192 + h * DIM;
                const float* z = gate_z + r * 4096 + h * DIM;
                const float f = rms_scale(o, DIM, NORM_EPS);
                for (int i = 0; i < DIM; i += 4)
                    vst1q_f32(o + i, vmulq_f32(vmulq_f32(vmulq_n_f32(vld1q_f32(o + i), f), vld1q_f32(y.out_norm + i)),
                                               vld1q_f32(z + i)));
                q80(o, out_q80 + r * 34 * 128 + h * 4 * 34, DIM);
            }
        },
        [] {});
}

void Engine::settle(int layers) {
    team.idle();
    for (int g = 0; g < layers - layers / 4 && n_pending; ++g)
        for (int h = 0; h < STATE_HEADS; ++h)
            for (int j = 0; j < DIM; ++j) {
                float* s = delta_state + ((size_t(g) * STATE_HEADS + h) * DIM + j) * DIM;
                for (int r = 0; r < n_pending; ++r) catch_up(s, g, h, j, r);
            }
    n_pending = 0;
}

} // namespace tridrake
