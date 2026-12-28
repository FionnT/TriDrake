// Hyper-connections: every layer reads a gated mix of four residual streams and adds its output to all four.
#include "cpu/engine.h"

namespace tridrake {

// ---- pieces
void Engine::sumup(const float* nw, bool quant) {
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < N_STREAM; ++c) {
            float s = 0;
            for (int u = 0; u < 128; ++u) s += psum[u][r][c];
            scale[r][c] = 1.f / std::sqrt(s / N_EMBD + NORM_EPS);
        }
        if (quant) seal(r);
    }
}

void Engine::seal(int r) {
    for (int c = 0; c < N_STREAM; ++c) seal(r, c);
}

void Engine::seal(int r, int c) {
    for (int b = 0; b < 64; ++b) {
        const f16 d = (f16) (stream_step[r * 256 + c * 64 + b] * scale[r][c]);
        memcpy(streams_q8 + r * STREAM_Q8_BYTES + (c * 64 + b) * 34, &d, 2);
    }
}

void Engine::quant_block(int r, int c, int b, const float* nw) {
    stream_step[r * 256 + c * 64 + b] =
        q8_block(streams + (size_t(r) * N_STREAM + c) * N_EMBD + b * 32, nw + c * N_EMBD + b * 32,
                 (int8_t*) (streams_q8 + r * STREAM_Q8_BYTES + (c * 64 + b) * 34 + 2));
}

// residual streams += w * o for outputs [i0, i0+16); then, block by block, quantize them for the next hyper-connection
void Engine::combine(int i0, const float (*o)[16], const float* nw, bool quant) {
    const int u = i0 / 16, b = i0 / 32;
    for (int r = 0; r < R; ++r) {
        if (tap) memcpy(tap_row + r * N_EMBD + i0, o[r], 64);
        for (int c = 0; c < N_STREAM; ++c) {
            float* p = streams + (size_t(r) * N_STREAM + c) * N_EMBD + i0;
            float32x4_t s = vdupq_n_f32(0);
            const float w = hc_out[r][c];
            for (int i = 0; i < 16; i += 4) {
                float32x4_t x = vfmaq_n_f32(vld1q_f32(p + i), vld1q_f32(o[r] + i), w);
                vst1q_f32(p + i, x);
                s = vfmaq_f32(s, x, x);
            }
            psum[u][r][c] = vaddvq_f32(s);
        }
    }
    if (pair_done[b].fetch_add(1, std::memory_order_acq_rel) == 1) {
        pair_done[b].store(0, std::memory_order_relaxed);
        if (quant)
            for (int r = 0; r < R; ++r)
                for (int c = 0; c < N_STREAM; ++c) quant_block(r, c, b, nw);
    }
}

// mixes the four streams of rows r0.. into `mixed`
void Engine::mixin(Me& me, const Mat& down, const Mat& up, const float* nw, int kinds, int r0, int l) {
    const uint8_t* x[MAX_ROWS];
    const uint8_t* xl[MAX_ROWS];
    const int C = R - r0;
    for (int r = 0; r < C; ++r) {
        x[r] = streams_q8 + (r0 + r) * STREAM_Q8_BYTES;
        xl[r] = hc_low_q8 + (r0 + r) * 272;
    }
    const int rows = down.rows;
    team.stage(
        me, T_HCDOWN, rows / 2,
        [&](int u) { mul(down, down.p + size_t(u) * 2 * down.rb, 2, x, C, hc_low + r0 * 320 + u * 2, 320); },
        [&] {
            for (int r = r0; r < R; ++r) {
                float* y = hc_low + r * 320;
                for (int i = 0; i < N_LOW; i += 4) vst1q_f32(y + i, vsilu(vmulq_n_f32(vld1q_f32(y + i), 0.25f)));
                q80(y, hc_low_q8 + r * 272, N_LOW);
                if (rows > N_LOW)
                    for (int c = 0; c < N_STREAM; ++c) hc_out[r][c] = 2.f * sigmoid1(0.25f * y[N_LOW + c]);
            }
        });
    team.stage(
        me, T_HCMIX, 128,
        [&](int u) {
            const int i0 = u * 16;
            float g[N_STREAM][MAX_ROWS * 16];
            for (int c = 0; c < N_STREAM; ++c) mul(up, up.p + size_t(c * N_EMBD + i0) * up.rb, 16, xl, C, g[c], 16);
            for (int r = r0; r < R; ++r) {
                float* m = mixed + r * N_EMBD + i0;
                for (int i = 0; i < 16; i += 4) {
                    float32x4_t a = vdupq_n_f32(0);
                    for (int c = 0; c < N_STREAM; ++c)
                        a = vfmaq_f32(
                            a,
                            vmulq_f32(vmulq_n_f32(vld1q_f32(streams + (size_t(r) * N_STREAM + c) * N_EMBD + i0 + i),
                                                  scale[r][c]),
                                      vld1q_f32(nw + c * N_EMBD + i0 + i)),
                            vsigmoid(vld1q_f32(g[c] + (r - r0) * 16 + i)));
                    vst1q_f32(m + i, vmulq_n_f32(a, 0.25f));
                }
                if (kinds & BF) {
                    memcpy(mixed_bf16 + r * N_EMBD + i0, m, 64);
                    to_bf16_precision(mixed_bf16 + r * N_EMBD + i0, 16);
                }
            }
            if (kinds & Q80) {
                const int b = i0 / 32;
                if (pair_done[b].fetch_add(1, std::memory_order_acq_rel) == 1) {
                    pair_done[b].store(0, std::memory_order_relaxed);
                    for (int r = r0; r < R; ++r) q80(mixed + r * N_EMBD + b * 32, mixed_q80 + r * 34 * 64 + b * 34, 32);
                }
            }
            if (kinds & Q8K) {
                const int b = i0 / 256;
                if (block_done[b].fetch_add(1, std::memory_order_acq_rel) == 15) {
                    block_done[b].store(0, std::memory_order_relaxed);
                    for (int r = r0; r < R; ++r) q8k(mixed + r * N_EMBD + b * 256, mixed_q8k + (r * 8 + b) * Q8K_BYTES);
                }
            }
        },
        [&] {
            if (tap && l >= 0) tap("hc_mixed", l, mixed.p, N_EMBD);
            if (kinds & FEAT)
                for (int r = 0; r < R; ++r)
                    memcpy(features + (size_t(r) * 5 + (l - 20) / 4) * 8 * Q8K_BYTES, mixed_q8k + r * 8 * Q8K_BYTES,
                           8 * Q8K_BYTES);
        });
}

// 4,096 -> 2,048, added to the streams
void Engine::out_stage(Me& me, const Mat& out, const float* nw, bool quant, const char* name, int l) {
    const uint8_t* x[MAX_ROWS];
    for (int r = 0; r < R; ++r) x[r] = out_q80 + r * 34 * 128;
    team.stage(
        me, T_OUT, 128,
        [&](int u) {
            float o[MAX_ROWS][16];
            mul(out, out.p + size_t(u) * 16 * out.rb, 16, x, R, o[0], 16);
            combine(u * 16, o, nw, quant);
        },
        [&] {
            sumup(nw, quant);
            if (tap) tap(name, l, tap_row.p, N_EMBD);
        });
}

} // namespace tridrake
