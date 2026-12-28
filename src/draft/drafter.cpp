#include "draft/drafter.h"
#include "base/wide.h"
#include "model/formats.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace tridrake {

std::string Drafter::problem(const std::string& path) {
    ggml_context* shapes = nullptr;
    gguf_context* const g = gguf_init_from_file(path.c_str(), {true, &shapes});
    if (!g) return "this is not a GGUF file, or it is damaged";
    std::string bad;
    std::error_code error;
    const uint64_t size = std::filesystem::file_size(wide(path), error);
    if (const std::string name = cut_off(g, error ? 0 : size); !name.empty())
        bad = "this file is not complete: " + name + " is cut off";

    // The inputs of the matrices are in Q8_K. The tables of the selector are read by row, in any format.
    enum Kind { MATRIX, TABLE, FLOATS };

    auto fits = [](ggml_type t, Kind kind) {
        return kind == FLOATS  ? t == GGML_TYPE_F32
               : kind == TABLE ? supported(t)
                               : ggml_get_type_traits_cpu(t)->vec_dot_type == GGML_TYPE_Q8_K;
    };
    auto need = [&](const std::string& name, int64_t inputs, int64_t rows, Kind kind) {
        if (!bad.empty()) return;
        const int64_t at = gguf_find_tensor(g, name.c_str());
        const ggml_tensor* const t = at < 0 ? nullptr : ggml_get_tensor(shapes, name.c_str());
        if (!t)
            bad = "this is not a draft model for Qwen4-35B-A3B: it has no " + name;
        else if (ggml_nelements(t) != inputs * rows || (t->ne[0] != inputs && kind != FLOATS))
            bad = "this draft model does not fit Qwen4-35B-A3B: " + name + " has another size";
        else if (!fits(t->type, kind))
            bad =
                "this draft model has a format that TriDrake does not know: " + name + " in " + ggml_type_name(t->type);
    };
    need("fc.weight", 5 * N_EMBD, N_EMBD, MATRIX);
    need("enc.output_norm.weight", N_EMBD, 1, FLOATS);
    need("output_norm.weight", N_EMBD, 1, FLOATS);
    need("selector_hidden.weight", N_EMBD, 256, MATRIX);
    need("selector_predecessor.weight", 256, N_VOCAB, TABLE);
    need("selector_successor.weight", 256, N_VOCAB, TABLE);
    for (int l = 0; l < N_DRAFT_LAYER; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* norm : {"attn_norm.weight", "ffn_norm.weight"}) need(b + norm, N_EMBD, 1, FLOATS);
        for (const char* norm : {"attn_q_norm.weight", "attn_k_norm.weight"}) need(b + norm, DDIM, 1, FLOATS);
        for (const char* base : {"attn_conv_base", "ffn_conv_base"}) need(b + base, N_EMBD, 4, FLOATS);
        for (const char* conv : {"attn_conv_proj.weight", "ffn_conv_proj.weight"}) need(b + conv, N_EMBD, 512, MATRIX);
        need(b + "attn_q.weight", N_EMBD, H * DDIM, MATRIX);
        for (const char* kv : {"attn_k.weight", "attn_v.weight"}) need(b + kv, N_EMBD, 2 * DDIM, MATRIX);
        need(b + "attn_output.weight", H * DDIM, N_EMBD, MATRIX);
        for (const char* up : {"ffn_gate.weight", "ffn_up.weight"}) need(b + up, N_EMBD, DFF, MATRIX);
        need(b + "ffn_down.weight", DFF, N_EMBD, MATRIX);
    }
    gguf_free(g);
    ggml_free(shapes);
    return bad;
}

Drafter::Drafter(const std::string& path, Engine& en, int shortlist) : e(en) {
    D.open(path);
    fc = D.mat("fc.weight", 5 * N_EMBD);
    encn = D.vec("enc.output_norm.weight");
    outn = D.vec("output_norm.weight");
    sh = D.mat("selector_hidden.weight", N_EMBD);
    sp = D.mat("selector_predecessor.weight", 256);
    sn = D.mat("selector_successor.weight", 256);
    for (int l = 0; l < N_DRAFT_LAYER; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        DraftLayer& y = L[l];
        y.an = D.vec(b + "attn_norm.weight");
        y.fn = D.vec(b + "ffn_norm.weight");
        y.ab = D.vec(b + "attn_conv_base");
        y.fb = D.vec(b + "ffn_conv_base");
        y.qn = D.vec(b + "attn_q_norm.weight");
        y.kn = D.vec(b + "attn_k_norm.weight");
        y.ap = D.mat(b + "attn_conv_proj.weight", N_EMBD);
        y.fp = D.mat(b + "ffn_conv_proj.weight", N_EMBD);
        y.q = D.mat(b + "attn_q.weight", N_EMBD);
        y.k = D.mat(b + "attn_k.weight", N_EMBD);
        y.v = D.mat(b + "attn_v.weight", N_EMBD);
        y.o = D.mat(b + "attn_output.weight", N_EMBD);
        y.g = D.mat(b + "ffn_gate.weight", N_EMBD);
        y.u = D.mat(b + "ffn_up.weight", N_EMBD);
        y.d = D.mat(b + "ffn_down.weight", DFF);
    }
    volatile uint64_t sink = 0;
    for (auto& [k, v] : D.where) {
        const auto& f = D.files[0];
        const uint8_t* p = f.base + gguf_get_data_offset(f.g) + gguf_get_tensor_offset(f.g, v.second);
        const size_t n = gguf_get_tensor_size(f.g, v.second);
        for (size_t o = 0; o < n; o += 4096) sink = sink + p[o];
    }
    const int M = Engine::MAX_ROWS;
    g.alloc(M * N_EMBD);
    kv.alloc(size_t(M) * N_DRAFT_LAYER * 512);
    h.alloc(MAX_BATCH * N_EMBD);
    x.alloc(MAX_BATCH * N_EMBD);
    dyn.alloc(MAX_BATCH * 512);
    q.alloc(MAX_BATCH * N_EMBD);
    kb.alloc(MAX_BATCH * 512);
    t.alloc(MAX_BATCH * N_EMBD);
    ff.alloc(MAX_BATCH * DFF);
    gate.alloc(MAX_BATCH * 256);
    K.alloc(size_t(N_DRAFT_LAYER) * 2 * DRING * DDIM);
    V.alloc(size_t(N_DRAFT_LAYER) * 2 * DRING * DDIM);
    gq.alloc(M * Q);
    xq.alloc(MAX_BATCH * Q);
    fq.alloc(MAX_BATCH * 24 * Q8K_BYTES);
    xhead = e.M.output;
    xrows.alloc(size_t(16384) * xhead.rb);
    if (!xhead.q8k) head_in.alloc(MAX_BATCH * N_EMBD / 32 * Q80_BYTES);
    choose(shortlist);
    e.capture = true;
}

// the drafter may only propose the first n token ids (roughly the most frequent), the special tokens and every token seen in the text; 0 = all
void Drafter::choose(int n) {
    nshort = n > 0 ? std::min(N_VOCAB, (n + 63) & ~63) : N_VOCAB;
    extra_ids.clear();
    in.assign(N_VOCAB, 0);
    std::fill(in.begin(), in.begin() + nshort, uint8_t(1));
    for (int i = 248044; i < N_VOCAB; ++i) allow(i);
    for (int id : e.history) allow(id);
}

void Drafter::allow(int id) {
    if (id < 0 || id >= N_VOCAB || in[id] || extra_ids.size() >= 16384) return;
    in[id] = 1;
    memcpy(xrows + extra_ids.size() * xhead.rb, xhead.p + size_t(id) * xhead.rb, xhead.rb);
    extra_ids.push_back(id);
} // tokens seen in the text join the short output head

void Drafter::rewind(int n, size_t extra) {
    have = n;
    while (extra_ids.size() > extra) {
        in[extra_ids.back()] = 0;
        extra_ids.pop_back();
    }
} // back to a snapshot of the engine

void Drafter::recall(const std::vector<int>& ids) {
    rewind(have, 0);
    for (int id : ids) allow(id);
}

void Drafter::embedding(int id, float* to) const {
    e.M.embd_f(e.M.embd.p + size_t(id) * e.M.embd.rb, to, N_EMBD);
}

void Drafter::choose_from(int next, int count, const float* scores, int wide, int list, const float* gates) {
    anchor = next;
    B = count + 1;
    const int nx = (int) extra_ids.size();
    for (int r = 1; r < B; ++r) {
        for (int w = 0; w < e.team.T; ++w) best[w][r].clear();
        Best& b = best[0][r];
        const float* p = scores + size_t(r) * wide;
        auto look = [&](int from, int n, auto&& id) {
            for (int i = 0; i < n; i += 4) {
                if (n - i >= 4 && vmaxvq_f32(vld1q_f32(p + from + i)) < b.low) continue;
                for (int k = i; k < std::min(n, i + 4); ++k)
                    if (p[from + k] >= b.low) b.add(p[from + k], id(k));
            }
        };
        look(0, std::min(nshort, list), [](int k) { return k; });
        look(list, nx, [&](int k) { return extra_ids[k]; });
        memcpy(gate + r * 256, gates + r * 256, 256 * sizeof(float));
    }
    pick();
}

void Drafter::work() {
    e.side_job([this](Me& me) { job(me); });
}

void Drafter::inject() {
    ip = e.pos;
    IR = e.n - e.pos;
    have = e.n;
    B = 0;
    for (int r = 0; r < IR; ++r) allow(e.tokens[r]);
    work();
}

void Drafter::inject(const float* const* f, int pos, int rows, const int* tok) {
    for (int s = 0; s < rows; s += Engine::MAX_ROWS) {
        const int m = std::min(Engine::MAX_ROWS, rows - s);
        for (int r = 0; r < m; ++r) {
            allow(tok[pos + s + r]);
            for (int k = 0; k < 5; ++k)
                for (int b = 0; b < 8; ++b)
                    q8k(f[k] + size_t(s + r) * N_EMBD + b * 256,
                        e.features + ((size_t(r) * 5 + k) * 8 + b) * Q8K_BYTES);
        }
        ip = pos + s;
        IR = m;
        have = pos + s + m;
        B = 0;
        work();
    }
}

void Drafter::draft(int next, int count) {
    ip = e.pos;
    IR = e.n - std::max(have, e.pos); // the engine has the features of the last pass and no others, whatever is missing
    have = e.n;
    dpos = e.n;
    anchor = next;
    B = count + 1;
    for (int r = 0; r < IR; ++r) allow(e.tokens[r]);
    work();
}

void Drafter::norm_quant(int r, const float* src, const float* w) {
    float* o = x + r * N_EMBD;
    const float f = rms_scale(src, N_EMBD, NORM_EPS);
    for (int i = 0; i < N_EMBD; i += 4)
        vst1q_f32(o + i, vmulq_f32(vmulq_n_f32(vld1q_f32(src + i), f), vld1q_f32(w + i)));
    quant(r);
}

void Drafter::quant(int r) {
    for (int b = 0; b < 8; ++b) q8k(x + r * N_EMBD + b * 256, xq + r * Q + b * Q8K_BYTES);
}

// per channel: this row and the row before, with weights of group and channel
void Drafter::conv(float* a, const float* cb, int side) {
    for (int r = B - 1; r >= 0; --r) {
        float* p = a + r * N_EMBD;
        const float *c = dyn + r * 512 + side * 256, *b0 = cb + side * 2 * N_EMBD, *b1 = b0 + N_EMBD;
        for (int i = 0; i < N_EMBD; i += 4) {
            float32x4_t v = vmulq_f32(vaddq_f32(vdupq_n_f32(c[i / 16]), vld1q_f32(b0 + i)), vld1q_f32(p + i));
            if (r)
                v = vaddq_f32(v, vmulq_f32(vaddq_f32(vdupq_n_f32(c[128 + i / 16]), vld1q_f32(b1 + i)),
                                           vld1q_f32(p - N_EMBD + i)));
            vst1q_f32(p + i, v);
        }
    }
}

void Drafter::job(Me& me) {
    Team& T = e.team;
    const int ir = IR, br = B;
    const uint8_t* in_[Engine::MAX_ROWS];
    if (ir) {
        for (int r = 0; r < ir; ++r) in_[r] = e.features + size_t(r) * 5 * Q;
        T.stage(
            me, T_DFEAT, 128, [&](int u) { mul(fc, fc.p + size_t(u) * 16 * fc.rb, 16, in_, ir, g + u * 16, N_EMBD); },
            [&] {
                for (int r = 0; r < ir; ++r) {
                    float* p = g + r * N_EMBD;
                    const float f = rms_scale(p, N_EMBD, NORM_EPS);
                    for (int i = 0; i < N_EMBD; ++i) p[i] *= f * encn[i];
                    for (int b = 0; b < 8; ++b) q8k(p + b * 256, gq + r * Q + b * Q8K_BYTES);
                    rope[r].set(ip + r);
                }
            });
        for (int r = 0; r < ir; ++r) in_[r] = gq + r * Q;
        T.stage(
            me, T_DFEAT, N_DRAFT_LAYER * 32,
            [&](int u) {
                const int l = u / 32, i = u % 32;
                const Mat& m = i < 16 ? L[l].k : L[l].v;
                mul(m, m.p + size_t(i % 16) * 16 * m.rb, 16, in_, ir, kv + l * 512 + i * 16, N_DRAFT_LAYER * 512);
            },
            [&] {
                for (int r = 0; r < ir; ++r)
                    for (int l = 0; l < N_DRAFT_LAYER; ++l)
                        store(l, ip + r, kv + (size_t(r) * N_DRAFT_LAYER + l) * 512, rope[r]);
            });
    }
    if (br < 2) return;
    for (int r = 0; r < br; ++r) in_[r] = xq + r * Q;
    T.stage(
        me, T_DBODY, br,
        [&](int r) {
            e.M.embd_f(e.M.embd.p + size_t(r ? MASK : anchor) * e.M.embd.rb, h + r * N_EMBD, N_EMBD);
            norm_quant(r, h + r * N_EMBD, L[0].an);
            drope[r].set(dpos + r);
        },
        [&] {
            for (int w = 0; w < T.T; ++w)
                for (auto& b : best[w]) b.clear();
        });
    for (int l = 0; l < N_DRAFT_LAYER; ++l) {
        const DraftLayer& y = L[l];
        auto part = [&](const Mat& m, int u, float* o, int os) {
            mul(m, m.p + size_t(u) * 16 * m.rb, 16, in_, br, o + u * 16, os);
        };
        T.stage(
            me, T_DBODY, 32, [&](int u) { part(y.ap, u, dyn.p, 512); },
            [&] {
                conv(x.p, y.ab, 0);
                for (int r = 0; r < br; ++r) quant(r);
            });
        T.stage(
            me, T_DBODY, 160,
            [&](int u) {
                if (u < 128)
                    part(y.q, u, q.p, N_EMBD);
                else if (u < 144)
                    part(y.k, u - 128, kb.p, 512);
                else
                    part(y.v, u - 144, kb + 256, 512);
            },
            [&] {
                for (int r = 0; r < br; ++r) store(l, dpos + r, kb + r * 512, drope[r]);
            });
        T.stage(
            me, T_DBODY, H * br, [&](int u) { attend(l, u / br, u % br); },
            [&] {
                for (int r = 0; r < br; ++r) quant(r);
            });
        T.stage(
            me, T_DBODY, 128, [&](int u) { part(y.o, u, t.p, N_EMBD); },
            [&] {
                conv(t.p, y.ab, 1);
                for (int r = 0; r < br; ++r) {
                    float *a = h + r * N_EMBD, *b = t + r * N_EMBD;
                    for (int i = 0; i < N_EMBD; ++i) a[i] = b[i] + a[i];
                    norm_quant(r, a, y.fn);
                }
            });
        T.stage(
            me, T_DBODY, 32, [&](int u) { part(y.fp, u, dyn.p, 512); },
            [&] {
                conv(x.p, y.fb, 0);
                for (int r = 0; r < br; ++r) quant(r);
            });
        T.stage(
            me, T_DBODY, DFF / 32,
            [&](int u) {
                float a[MAX_BATCH * 32], b[MAX_BATCH * 32];
                mul(y.g, y.g.p + size_t(u) * 32 * y.g.rb, 32, in_, br, a, 32);
                mul(y.u, y.u.p + size_t(u) * 32 * y.u.rb, 32, in_, br, b, 32);
                for (int r = 0; r < br; ++r)
                    for (int i = 0; i < 32; i += 4)
                        vst1q_f32(ff + r * DFF + u * 32 + i,
                                  vmulq_f32(vsilu(vld1q_f32(a + r * 32 + i)), vld1q_f32(b + r * 32 + i)));
                if (e.block_done[u / 8].fetch_add(1, std::memory_order_acq_rel) == 7) {
                    e.block_done[u / 8].store(0, std::memory_order_relaxed);
                    for (int r = 0; r < br; ++r) q8k(ff + r * DFF + u / 8 * 256, fq + (r * 24 + u / 8) * Q8K_BYTES);
                }
            },
            [] {});
        const uint8_t* fin[MAX_BATCH];
        for (int r = 0; r < br; ++r) fin[r] = fq + r * 24 * Q8K_BYTES;
        T.stage(
            me, T_DBODY, 128,
            [&](int u) { mul(y.d, y.d.p + size_t(u) * 16 * y.d.rb, 16, fin, br, t + u * 16, N_EMBD); },
            [&] {
                conv(t.p, y.fb, 1);
                for (int r = 0; r < br; ++r) {
                    float *a = h + r * N_EMBD, *b = t + r * N_EMBD;
                    for (int i = 0; i < N_EMBD; ++i) a[i] = b[i] + a[i];
                    norm_quant(r, a, l + 1 < N_DRAFT_LAYER ? L[l + 1].an : outn);
                    if (l + 1 == N_DRAFT_LAYER && !xhead.q8k)
                        q80(x + r * N_EMBD, head_in + r * N_EMBD / 32 * Q80_BYTES, N_EMBD);
                }
            });
    }
    const int nx = (int) extra_ids.size(), us = nshort / 64, ux = (nx + 63) / 64, m = br - 1;
    const Mat& o = e.M.output;
    const uint8_t* to_head[MAX_BATCH];
    for (int r = 0; r < br; ++r) to_head[r] = o.q8k ? in_[r] : head_in + r * N_EMBD / 32 * Q80_BYTES;
    T.stage(
        me, T_DHEAD, us + ux + 16,
        [&](int u) {
            if (u >= us + ux) {
                mul(sh, sh.p + size_t(u - us - ux) * 16 * sh.rb, 16, in_ + 1, m, gate + 256 + (u - us - ux) * 16, 256);
                return;
            }
            float s[MAX_BATCH * 64];
            const bool ext = u >= us;
            const int i0 = ext ? (u - us) * 64 : u * 64, n = ext ? std::min(64, nx - i0) : 64;
            mul(o, (ext ? xrows.p : o.p) + size_t(i0) * o.rb, (n + 1) & ~1, to_head + 1, m, s, 64);
            for (int r = 0; r < m; ++r) {
                Best& b = best[me.t][r + 1];
                const float* p = s + r * 64;
                for (int i = 0; i < n; i += 4) {
                    if (n - i >= 4 && vmaxvq_f32(vld1q_f32(p + i)) < b.low) continue;
                    for (int k = i; k < std::min(n, i + 4); ++k)
                        if (p[k] >= b.low) b.add(p[k], ext ? extra_ids[i0 + k] : i0 + k);
                }
            }
        },
        [&] { pick(); });
}

void Drafter::store(int l, int p, float* k, const RopeN<64>& ro) {
    for (int a = 0; a < 2; ++a) {
        float* c = k + a * DDIM;
        const float f = rms_scale(c, DDIM, NORM_EPS);
        for (int i = 0; i < DDIM; ++i) c[i] *= f * L[l].kn[i];
        ro.apply(c);
        const size_t at = ((size_t(l) * 2 + a) * DRING + (p & (DRING - 1))) * DDIM;
        to_f16(c, K + at, DDIM);
        to_f16(k + 256 + a * DDIM, V + at, DDIM);
    }
}

void Drafter::attend(int l, int hd, int r) {
    float* v = q + r * N_EMBD + hd * DDIM;
    const float f = rms_scale(v, DDIM, NORM_EPS);
    for (int i = 0; i < DDIM; ++i) v[i] *= f * L[l].qn[i];
    drope[r].apply(v);
    f16 qh[DDIM];
    to_f16(v, qh, DDIM);
    const int p1 = dpos + r, p0 = std::max(0, p1 - WINDOW + 1), n = p1 - p0 + 1;
    const f16 *kk = K + (size_t(l) * 2 + hd / 8) * DRING * DDIM, *vv = V + (size_t(l) * 2 + hd / 8) * DRING * DDIM;
    float w[WINDOW + 4];
    float mx = -INFINITY;
    const float sc = 1.f / std::sqrt((float) DDIM);
    for (int j = 0; j < n; ++j) {
        w[j] = dot16(kk + size_t((p0 + j) & (DRING - 1)) * DDIM, qh, DDIM) * sc;
        mx = std::max(mx, w[j]);
    }
    for (int j = n; j < ((n + 3) & ~3); ++j) w[j] = -INFINITY;
    float32x4_t z = vdupq_n_f32(0);
    for (int j = 0; j < n; j += 4) {
        const float32x4_t a = vexp(vsubq_f32(vld1q_f32(w + j), vdupq_n_f32(mx)));
        vst1q_f32(w + j, a);
        z = vaddq_f32(z, a);
    }
    const float iz = 1.f / vaddvq_f32(z);
    float32x4_t o[DDIM / 4];
    for (auto& a : o) a = vdupq_n_f32(0);
    for (int j = 0; j < n; ++j) {
        const float c = w[j] * iz;
        if (c < 1e-9f) continue;
        const f16* s = vv + size_t((p0 + j) & (DRING - 1)) * DDIM;
        for (int i = 0; i < DDIM / 8; ++i) {
            const float16x8_t a = vld1q_f16(s + 8 * i);
            o[2 * i] = vfmaq_n_f32(o[2 * i], vcvt_f32_f16(vget_low_f16(a)), c);
            o[2 * i + 1] = vfmaq_n_f32(o[2 * i + 1], vcvt_high_f32_f16(a), c);
        }
    }
    for (int i = 0; i < DDIM / 4; ++i) vst1q_f32(x + r * N_EMBD + hd * DDIM + 4 * i, o[i]);
}

// candidates of each row plus a learned pair score between neighbours; walk greedily
void Drafter::pick() {
    int prev = anchor;
    if (keep) lattice.clear();
    for (int j = 1; j < B; ++j) {
        Best c;
        c.clear();
        for (int w = 0; w < e.team.T; ++w)
            for (int i = 0; i < best[w][j].count; ++i) c.add(best[w][j].v[i], best[w][j].id[i]);
        float p[256], n[256], s[TOP];
        to_floats(sp.type, sp.p + size_t(prev) * sp.rb, p, 256);
        const float* ga = gate + j * 256;
        for (int i = 0; i < 256; ++i) p[i] *= ga[i];
        int b = 0;
        for (int k = 0; k < c.count; ++k) {
            to_floats(sn.type, sn.p + size_t(c.id[k]) * sn.rb, n, 256);
            s[k] = dotf(n, p, 256) + c.v[k];
            if (s[k] > s[b]) b = k;
            if (keep) {
                lattice.push_back((float) c.id[k]);
                lattice.push_back(s[k]);
            }
        }
        float z = 0;
        for (int k = 0; k < c.count; ++k) z += std::exp(s[k] - s[b]);
        guess[j - 1] = prev = c.id[b];
        prob[j - 1] = 1.f / z;
    }
}

} // namespace tridrake
