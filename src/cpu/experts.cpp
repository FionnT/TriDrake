// Mixture of experts: 8 of 256 per token plus a shared one. Rows of a pass that use the same expert share its weights in the cache.
#include "cpu/engine.h"
#include <algorithm>

namespace tridrake {

void Engine::experts(Me& me, int l, const float* nw, bool quant) {
    const Layer& y = M.L[l];
    team.stage(
        me, T_ROUTER, 128,
        [&](int u) {
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < 2; ++k)
                    router_logits[r * N_EXPERT + u * 2 + k] =
                        dotf((const float*) (y.router.p + size_t(u * 2 + k) * y.router.rb), mixed + r * N_EMBD, N_EMBD);
        },
        [&] {
            int at[N_EXPERT];
            for (int& i : at) i = -1;
            n_used = 0;
            for (int r = 0; r < R; ++r) {
                const float* q = router_logits + r * N_EXPERT;
                int top[N_ACTIVE];
                float v[N_ACTIVE];
                int c = 0;
                for (int i = 0; i < N_EXPERT; ++i) {
                    if (c == N_ACTIVE && q[i] <= v[N_ACTIVE - 1]) continue;
                    int j = c < N_ACTIVE ? c++ : N_ACTIVE - 1;
                    while (j > 0 && v[j - 1] < q[i]) {
                        v[j] = v[j - 1];
                        top[j] = top[j - 1];
                        --j;
                    }
                    v[j] = q[i];
                    top[j] = i;
                }
                float s = 0;
                for (int j = 0; j < N_ACTIVE; ++j) s += expert_weight[r][j] = std::exp(v[j] - v[0]);
                for (int j = 0; j < N_ACTIVE; ++j) expert_weight[r][j] /= s;
                for (int j = 0; j < N_ACTIVE; ++j) {
                    int& e = at[top[j]];
                    if (e < 0) {
                        e = n_used++;
                        used_experts[e].id = top[j];
                        used_experts[e].m = 0;
                    }
                    used_experts[e].row[used_experts[e].m] = r;
                    used_experts[e].slot[used_experts[e].m++] = j;
                }
                shared_gate[r] = sigmoid1(dotf(y.shared_weight, mixed + r * N_EMBD, N_EMBD));
            }
            std::sort(used_experts, used_experts + n_used,
                      [](const UsedExpert& p, const UsedExpert& q) { return p.id < q.id; });
        }); // same order of addition whatever rows share the pass
    team.stage(
        me, T_EXPUP, n_used * 16 + 32,
        [&](int u) {
            float a[MAX_ROWS * 32], b[MAX_ROWS * 32];
            const uint8_t* x[MAX_ROWS];
            if (u >= n_used * 16) {
                const int i0 = (u - n_used * 16) * 16;
                for (int r = 0; r < R; ++r) x[r] = mixed_q80 + r * 34 * 64;
                mul(y.shared_gate, y.shared_gate.p + size_t(i0) * y.shared_gate.rb, 16, x, R, a, 16);
                mul(y.shared_up, y.shared_up.p + size_t(i0) * y.shared_up.rb, 16, x, R, b, 16);
                for (int r = 0; r < R; ++r)
                    for (int i = 0; i < 16; i += 4)
                        vst1q_f32(shared_h + r * N_FF + i0 + i,
                                  vmulq_f32(vsilu(vld1q_f32(a + r * 16 + i)), vld1q_f32(b + r * 16 + i)));
                if (pair_done[i0 / 32].fetch_add(1, std::memory_order_acq_rel) == 1) {
                    pair_done[i0 / 32].store(0, std::memory_order_relaxed);
                    for (int r = 0; r < R; ++r)
                        q80(shared_h + r * N_FF + i0 / 32 * 32, shared_h_q80 + r * 34 * 16 + i0 / 32 * 34, 32);
                }
                return;
            }
            const UsedExpert& e = used_experts[u / 16];
            const int i0 = u % 16 * 32;
            for (int c = 0; c < e.m; ++c) x[c] = mixed_q8k + e.row[c] * 8 * Q8K_BYTES;
            const size_t w0 = size_t(e.id) * N_FF + i0;
            if (y.gate_tiles) {
                mul(y.gate_tiles, w0 / 32, x, e.m, a);
                mul(y.up_tiles, w0 / 32, x, e.m, b);
            } else {
                mul(y.gate, y.gate.p + w0 * y.gate.rb, 32, x, e.m, a, 32);
                mul(y.up, y.up.p + w0 * y.up.rb, 32, x, e.m, b, 32);
            }
            for (int c = 0; c < e.m; ++c) {
                float* o = expert_h + (size_t(e.row[c]) * N_ACTIVE + e.slot[c]) * N_FF + i0;
                for (int i = 0; i < 32; i += 4)
                    vst1q_f32(o + i, vmulq_f32(vsilu(vld1q_f32(a + c * 32 + i)), vld1q_f32(b + c * 32 + i)));
            }
            const int b2 = u / 8;
            if (block_done[b2].fetch_add(1, std::memory_order_acq_rel) == 7) {
                block_done[b2].store(0, std::memory_order_relaxed);
                for (int c = 0; c < e.m; ++c) {
                    const size_t s = size_t(e.row[c]) * N_ACTIVE + e.slot[c];
                    q8k(expert_h + s * N_FF + i0 / 256 * 256, qh + (s * 2 + i0 / 256) * Q8K_BYTES);
                }
            }
        },
        [] {});
    const int W = y.down_tiles ? 32 : 16;
    team.stage(
        me, T_EXPDOWN, N_EMBD / W,
        [&](int u) { // tiles come in strips of 32 rows
            float o[2][MAX_ROWS][16] = {}, t[MAX_ROWS * 32];
            const uint8_t* x[MAX_ROWS];
            const int i0 = u * W;
            for (int k = 0; k < n_used; ++k) {
                const UsedExpert& e = used_experts[k];
                for (int c = 0; c < e.m; ++c) x[c] = qh + (size_t(e.row[c]) * N_ACTIVE + e.slot[c]) * 2 * Q8K_BYTES;
                if (y.down_tiles)
                    mul(y.down_tiles, (size_t(e.id) * N_EMBD + i0) / 32, x, e.m, t);
                else
                    mul(y.down, y.down.p + (size_t(e.id) * N_EMBD + i0) * y.down.rb, 16, x, e.m, t, 16);
                for (int c = 0; c < e.m; ++c) {
                    const float w = expert_weight[e.row[c]][e.slot[c]];
                    for (int j = 0; j < W; j += 4) {
                        float* d = o[j / 16][e.row[c]] + j % 16;
                        vst1q_f32(d, vfmaq_n_f32(vld1q_f32(d), vld1q_f32(t + c * W + j), w));
                    }
                }
            }
            for (int r = 0; r < R; ++r) x[r] = shared_h_q80 + r * 34 * 16;
            for (int g = 0; g < W / 16; ++g) {
                const int i1 = i0 + g * 16;
                mul(y.shared_down, y.shared_down.p + size_t(i1) * y.shared_down.rb, 16, x, R, t, 16);
                for (int r = 0; r < R; ++r)
                    for (int i = 0; i < 16; i += 4)
                        vst1q_f32(o[g][r] + i,
                                  vfmaq_n_f32(vld1q_f32(o[g][r] + i), vld1q_f32(t + r * 16 + i), shared_gate[r]));
                combine(i1, o[g], nw, quant);
            }
        },
        [&] {
            sumup(nw, quant);
            if (tap) {
                tap("ffn_out", l, tap_row.p, N_EMBD);
                tap("l_last", l, streams.p, N_STREAM * N_EMBD);
                if (reseed)
                    for (int r = 0; r < R; ++r)
                        for (int c = 0; c < N_STREAM; ++c) {
                            scale[r][c] = rms_scale(streams + (size_t(r) * N_STREAM + c) * N_EMBD, N_EMBD, NORM_EPS);
                            for (int b = 0; b < 64; ++b) quant_block(r, c, b, nw);
                            seal(r, c);
                        }
            }
        });
}

} // namespace tridrake
