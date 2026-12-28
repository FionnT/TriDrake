// The n-gram layer: 16 rows per token from a 11.5 GB table on the SSD, chosen by hashes of the last two and three tokens.
#include "cpu/engine.h"
#include "model/formats.h"
#include "model/ngram.h"

namespace tridrake {

// ---- n-gram rows: 16 random reads per token, on an efficiency core while layer 0 runs
void Engine::hash(int r) {
    ngram_ids([this](int p) { return p >= pos ? tokens[p - pos] : history[p]; }, pos + r, ngram_id + r * NGRAM_ROWS);
}

void Engine::fetch() {
    io_t[1] = ticks();
    M.ngram_read(ngram_id, size_t(R) * 16, ngram_file.p);
    io_t[2] = ticks();
    for (int i = 0; i < R * 16; ++i)
        to_floats(M.ngram.type, ngram_file + size_t(i) * M.ngram.rb, ngram_rows + size_t(i) * 128, 128);
    for (int r = 0; r < R; ++r) {
        if (tap) tap("ple_embd", -1, ngram_rows + r * N_EMBD, -r - 1);
        to_bf16_precision(ngram_rows + r * N_EMBD, N_EMBD);
    }
    io_t[3] = ticks();
    for (int i = 0; i < 3; ++i) io_sum[i] += io_t[i + 1] - io_t[i];
}

// reads the n-gram rows into the streams before layer 1
void Engine::ngram_layer(Me& me) {
    const uint8_t* x[MAX_ROWS];
    for (int r = 0; r < R; ++r) x[r] = (const uint8_t*) (ngram_rows + r * N_EMBD);
    const Layer& y = M.L[1];
    team.stage(
        me, T_PLE, 640,
        [&](int u) {
            if (io_ready.load(std::memory_order_acquire) != passes) wait_rows();
            const Mat& m = u < 512 ? M.pkey : M.pval;
            const int i = (u < 512 ? u : u - 512) * 16;
            mul(m, m.p + size_t(i) * m.rb, 16, x, R, ngram_out + (u < 512 ? 0 : 8192) + i, 8192 + N_EMBD);
        },
        [] {});
    team.stage(
        me, T_PLE, N_STREAM,
        [&](int c) {
            for (int r = 0; r < R; ++r) {
                float *key = ngram_out + r * (8192 + N_EMBD) + c * N_EMBD,
                      *h = streams + (size_t(r) * N_STREAM + c) * N_EMBD;
                const float *val = ngram_out + r * (8192 + N_EMBD) + 8192, *nk = M.pnk + c * N_EMBD,
                            *nq = M.pnq + c * N_EMBD, *nc = M.pnc + c * N_EMBD;
                const float fk = rms_scale(key, N_EMBD, NORM_EPS), fq = scale[r][c];
                float32x4_t s = vdupq_n_f32(0);
                for (int i = 0; i < N_EMBD; i += 4)
                    s = vfmaq_f32(s, vmulq_f32(vmulq_n_f32(vld1q_f32(key + i), fk), vld1q_f32(nk + i)),
                                  vmulq_f32(vmulq_n_f32(vld1q_f32(h + i), fq), vld1q_f32(nq + i)));
                const float v = vaddvq_f32(s) / std::sqrt((float) N_EMBD),
                            g = sigmoid1((v > 0   ? 1.f
                                          : v < 0 ? -1.f
                                                  : 0.f) *
                                         std::sqrt(std::max(std::fabs(v), 1e-6f)));
                for (int i = 0; i < N_EMBD; ++i) key[i] = val[i] * g;
                const float fg = rms_scale(key, N_EMBD, NORM_EPS);
                float* pr[4];
                for (int k = 0; k < 4; ++k)
                    pr[k] = ngram_ring + size_t((pos + r - 9 + 3 * k) & (RING - 1)) * 8192 + c * N_EMBD;
                for (int i = 0; i < N_EMBD; ++i) pr[3][i] = key[i] * fg * nc[i];
                const float* w = &M.pconv[c * N_EMBD];
                for (int i = 0; i < N_EMBD; i += 4) {
                    float32x4_t a = vmulq_f32(vld1q_f32(pr[0] + i), vld1q_f32(w + i));
                    for (int k = 1; k < 4; ++k) a = vfmaq_f32(a, vld1q_f32(pr[k] + i), vld1q_f32(w + k * 8192 + i));
                    vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vaddq_f32(vld1q_f32(key + i), vsilu(a))));
                }
                scale[r][c] = rms_scale(h, N_EMBD, NORM_EPS);
                for (int b = 0; b < 64; ++b) quant_block(r, c, b, y.hc_norm[0]);
                seal(r, c);
            }
        },
        [&] {
            if (tap) tap("after_ple", 1, streams.p, N_STREAM * N_EMBD);
        });
}

} // namespace tridrake
