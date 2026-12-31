#include "cpu/expert_batch.h"
#include <algorithm>

namespace tridrake {

constexpr int ENTERING = N_EMBD / 256, HIDDEN = N_FF / 256; // blocks of Q8_K

ExpertBatch::ExpertBatch(Engine& e, int most) : e(e) {
    inputs.alloc(size_t(most) * ENTERING * Q8K_BYTES);
    hidden.alloc(size_t(most) * N_ACTIVE * HIDDEN * Q8K_BYTES);
    for (int t = 0; t < e.team.T; ++t) sums[t].resize(size_t(most) * 32);
}

bool ExpertBatch::run(int layer, int n, const float* x, const int* ids, const float* share, float* out) {
    const Layer& y = e.M.L[layer];
    for (auto& u : uses) u.clear();
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < N_ACTIVE; ++j) {
            const int id = ids[r * N_ACTIVE + j];
            if (id < 0 || id >= N_EXPERT) return false;
            uses[id].push_back({r, j});
        }
    units.clear();
    for (int i = 0; i < N_EXPERT; ++i)
        for (int half = 0; half < HIDDEN; ++half)
            for (int c = 0; c < (int) uses[i].size(); c += COLUMNS)
                units.push_back({i, half, c, std::min(COLUMNS, (int) uses[i].size() - c)});
    auto hidden_at = [&](const Use& u) {
        return hidden + (size_t(u.row) * N_ACTIVE + u.slot) * HIDDEN * Q8K_BYTES;
    };

    e.side_job([&](Me& me) {
        Team& team = e.team;
        team.stage(
            me, T_ROUTER, n,
            [&](int r) {
                for (int k = 0; k < ENTERING; ++k)
                    q8k(x + size_t(r) * N_EMBD + k * 256, inputs + (size_t(r) * ENTERING + k) * Q8K_BYTES);
            },
            [] {});
        team.stage(
            me, T_EXPUP, (int) units.size(),
            [&](int u) {
                const Unit& w = units[u];
                const Use* const use = &uses[w.id][w.first];
                const uint8_t* xs[COLUMNS];
                float gate[COLUMNS * 32], up[COLUMNS * 32], both[COLUMNS][256];
                for (int c = 0; c < w.count; ++c) xs[c] = inputs + size_t(use[c].row) * ENTERING * Q8K_BYTES;
                for (int s = 0; s < 256 / 32; ++s) {
                    const size_t strip = (size_t(w.id) * N_FF + w.half * 256) / 32 + s;
                    mul(y.gate_tiles, strip, xs, w.count, gate);
                    mul(y.up_tiles, strip, xs, w.count, up);
                    for (int c = 0; c < w.count; ++c)
                        for (int i = 0; i < 32; i += 4)
                            vst1q_f32(both[c] + s * 32 + i,
                                      vmulq_f32(vsilu(vld1q_f32(gate + c * 32 + i)), vld1q_f32(up + c * 32 + i)));
                }
                for (int c = 0; c < w.count; ++c) q8k(both[c], hidden_at(use[c]) + w.half * Q8K_BYTES);
            },
            [] {});
        // every unit adds up 32 of the outputs, always in the order of the experts
        team.stage(
            me, T_EXPDOWN, N_EMBD / 32,
            [&](int u) {
                float* const sum = sums[me.t].data();
                std::fill_n(sum, size_t(n) * 32, 0.f);
                float part[COLUMNS * 32];
                const uint8_t* xs[COLUMNS];
                for (int i = 0; i < N_EXPERT; ++i)
                    for (int first = 0; first < (int) uses[i].size(); first += COLUMNS) {
                        const Use* const use = &uses[i][first];
                        const int count = std::min(COLUMNS, (int) uses[i].size() - first);
                        for (int c = 0; c < count; ++c) xs[c] = hidden_at(use[c]);
                        mul(y.down_tiles, size_t(i) * (N_EMBD / 32) + u, xs, count, part);
                        for (int c = 0; c < count; ++c) {
                            const float w = share[use[c].row * N_ACTIVE + use[c].slot];
                            float* const to = sum + size_t(use[c].row) * 32;
                            for (int j = 0; j < 32; j += 4)
                                vst1q_f32(to + j, vfmaq_n_f32(vld1q_f32(to + j), vld1q_f32(part + c * 32 + j), w));
                        }
                    }
                for (int r = 0; r < n; ++r) std::copy_n(sum + size_t(r) * 32, 32, out + size_t(r) * N_EMBD + u * 32);
            },
            [] {});
    });
    return true;
}

} // namespace tridrake
