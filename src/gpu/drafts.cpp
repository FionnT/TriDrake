#include "gpu/drafts.h"
#include "base/clock.h"
#include "math/tiles.h"
#include <algorithm>
#include <cstring>

namespace tridrake {

static constexpr int GROUPS = 16; // PARTS in writer.cl
static constexpr size_t RINGS = size_t(Drafter::N_DRAFT_LAYER) * 2 * Drafter::DRING * Drafter::DDIM;

const char* GpuDrafts::open() {
    // all matrices as tiles in one piece of memory
    static const char* const PARTS[] = {"attn_conv_proj", "ffn_conv_proj", "attn_q", "attn_k",  "attn_v",
                                        "attn_output",    "ffn_gate",      "ffn_up", "ffn_down"};
    std::vector<std::string> names = {"fc.weight", "selector_hidden.weight"};
    for (int l = 0; l < LAYERS; ++l)
        for (const char* part : PARTS) names.push_back("blk." + std::to_string(l) + "." + part + ".weight");
    const Model& M = D.model();
    std::map<std::string, int> texel;
    size_t total = 0;
    for (const auto& name : names) {
        const ggml_tensor* t = M.tensor(name).first;
        if ((t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K) || t->ne[1] % 32)
            return "this draft model has a format that the GPU's programs do not know";
        texel[name] = int(total / 16);
        total += tile_bytes(t->type) * (t->ne[0] / 32) * (t->ne[1] / 32);
    }
    auto* tiles = P.take<uint8_t>(total);
    if (!tiles) return P.err;
    for (const auto& name : names) {
        const auto [t, file] = M.tensor(name);
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        uint8_t* to = tiles + size_t(texel[name]) * 16;
        for (int64_t r = 0; r < t->ne[1]; r += 32)
            for (int c = 0; c < int(t->ne[0] / 32); ++c, to += tile_bytes(t->type))
                pack_tile(t->type, file + r * row, row, c, to);
    }
    const Programs::Image w = P.image(tiles, total);
    auto copy = [&](const float* from, size_t n) {
        float* p = P.take<float>(n);
        if (p) memcpy(p, from, n * sizeof(float));
        return p;
    };
    auto vec = [&](const std::string& name, size_t n) {
        return copy(M.vec(name), n);
    };

    constexpr size_t T = MOST;
    where = P.take<int>(4);
    ids = P.take<int>(EXTRA);
    rows = P.take<float>(2 * N_EMBD);
    read_angles = P.take<float>(T * 128);
    angles = P.take<float>(T * 128);
    scores = P.take<float>(T * WIDE);
    gates = P.take<float>(T * 256);
    K = P.take<uint16_t>(RINGS);
    V = P.take<uint16_t>(RINGS);
    // working memory, see writer.cl
    auto *fq = P.take<uint32_t>(T * 320 * 8), *gq = P.take<uint32_t>(T * 64 * 8), *xq = P.take<uint32_t>(T * 64 * 8),
         *yq = P.take<uint32_t>(T * 64 * 8), *eq = P.take<uint32_t>(T * 192 * 8);
    auto *fd = P.take<float>(T * 320), *fs = P.take<float>(T * 320), *g = P.take<float>(T * N_EMBD),
         *gd = P.take<float>(T * 64), *gs = P.take<float>(T * 64), *kvs = P.take<float>(T * LAYERS * 512),
         *h = P.take<float>(T * N_EMBD), *norms = P.take<float>(T), *xd = P.take<float>(T * 64),
         *xs = P.take<float>(T * 64), *yd = P.take<float>(T * 64), *ys = P.take<float>(T * 64),
         *mix = P.take<float>(T * 512), *qr = P.take<float>(T * N_EMBD), *q = P.take<float>(T * N_EMBD),
         *kv = P.take<float>(T * 512), *fit = P.take<float>(T * 2 * GROUPS * (Drafter::WINDOW / GROUPS) * 8),
         *top = P.take<float>(T * 2 * GROUPS * 8), *sums = P.take<float>(T * 2 * GROUPS * 8 * 128),
         *shares = P.take<float>(T * 2 * GROUPS * 8), *y = P.take<float>(T * N_EMBD), *ed = P.take<float>(T * 192),
         *es = P.take<float>(T * 192), *key_norms = P.take<float>(LAYERS * 128);
    if (P.err) return P.err;
    const float *after_features = vec("enc.output_norm.weight", N_EMBD), *after_all = vec("output_norm.weight", N_EMBD);
    const float *before[LAYERS], *between[LAYERS], *attention_mix[LAYERS], *inner_mix[LAYERS], *query_norm[LAYERS];
    for (int l = 0; l < LAYERS; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        before[l] = vec(b + "attn_norm.weight", N_EMBD);
        between[l] = vec(b + "ffn_norm.weight", N_EMBD);
        attention_mix[l] = vec(b + "attn_conv_base", 4 * N_EMBD);
        inner_mix[l] = vec(b + "ffn_conv_base", 4 * N_EMBD);
        query_norm[l] = vec(b + "attn_q_norm.weight", 128);
        memcpy(key_norms + l * 128, M.vec(b + "attn_k_norm.weight"), 128 * sizeof(float));
    }
    if (P.err) return P.err;
    auto six = [&](const std::string& name) {
        return M.tensor(name).first->type == GGML_TYPE_Q6_K;
    };
    for (int l = 0; l < LAYERS; ++l)
        if (six("blk." + std::to_string(l) + ".ffn_gate.weight") || six("blk." + std::to_string(l) + ".ffn_up.weight"))
            return "this draft model has a format that the GPU's programs do not know";
    auto* kept = P.take<int>(LAYERS * 4); // for draft_kept
    if (P.err) return P.err;
    for (int l = 0; l < LAYERS; ++l)
        for (int v = 0; v < 2; ++v) {
            const std::string name = "blk." + std::to_string(l) + (v ? ".attn_v.weight" : ".attn_k.weight");
            kept[(l * 2 + v) * 2] = texel[name];
            kept[(l * 2 + v) * 2 + 1] = six(name);
        }
    const auto [head, head_at] = steps.head();
    for (int t = 1; t <= MOST; ++t) {
        auto& read = reading[t];
        auto& draft = drafting[t];
        P.add(read, t, "draft_features", t * 5, 0, steps.features_memory(), fq, fd, fs);
        P.add(read, t, six("fc.weight") ? "draft_product6" : "draft_product", 64, 0, w, texel["fc.weight"], 320, N_EMBD,
              fq, fd, fs, g);
        P.add(read, t, "draft_norm", t, 0, g, after_features, gq, gd, gs);
        P.add(read, t, "draft_kept", LAYERS * 16, 0, w, kept, LAYERS, gq, gd, gs, kvs);
        P.add(read, t, "draft_keep", LAYERS * 2, 0, kvs, LAYERS, key_norms, where, read_angles, K, V);
        if (t < 2) continue;
        P.add(draft, t, "draft_begin", t, 0, rows, before[0], h, norms, xq, xd, xs);
        for (int l = 0; l < LAYERS; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            auto product = [&](const char* name, int strips, int kb, int wide, uint32_t* in, float* step, float* sum,
                               float* out) {
                P.add(draft, t, six(b + name + ".weight") ? "draft_product6" : "draft_product", strips, 0, w,
                      texel[b + name + ".weight"], kb, wide, in, step, sum, out);
            };
            uint16_t *k_ring = K + size_t(l) * 2 * Drafter::DRING * Drafter::DDIM,
                     *v_ring = V + size_t(l) * 2 * Drafter::DRING * Drafter::DDIM;
            product("attn_conv_proj", 16, 64, 512, xq, xd, xs, mix);
            P.add(draft, t, "draft_before", t, 0, h, before[l], norms, mix, attention_mix[l], yq, yd, ys);
            P.add(draft, t, "draft_qkv", 64 + 8 + 8, 0, w, texel[b + "attn_q.weight"], texel[b + "attn_k.weight"],
                  texel[b + "attn_v.weight"],
                  six(b + "attn_q.weight") + 2 * six(b + "attn_k.weight") + 4 * six(b + "attn_v.weight"), yq, yd, ys,
                  qr, kv);
            P.add(draft, t, "draft_turned", 16 + 2, 0, qr, query_norm[l], angles, q, kv, key_norms + l * 128, where,
                  k_ring, v_ring);
            P.add(draft, t, "draft_attend", t * 2 * GROUPS, 0, q, k_ring, where, fit, top);
            P.add(draft, t, "draft_collect", t * 2 * GROUPS, 0, fit, top, v_ring, where, sums, shares);
            P.add(draft, t, "draft_attended", t, 0, sums, shares, yq, yd, ys);
            product("attn_output", 64, 64, N_EMBD, yq, yd, ys, y);
            P.add(draft, t, "draft_behind", t, 0, y, mix, attention_mix[l], between[l], h, norms, xq, xd, xs);
            product("ffn_conv_proj", 16, 64, 512, xq, xd, xs, mix);
            P.add(draft, t, "draft_before", t, 0, h, between[l], norms, mix, inner_mix[l], yq, yd, ys);
            P.add(draft, t, "draft_inner", 192, 0, w, texel[b + "ffn_gate.weight"], texel[b + "ffn_up.weight"], yq, yd,
                  ys, eq, ed, es);
            product("ffn_down", 64, 192, N_EMBD, eq, ed, es, y);
            P.add(draft, t, "draft_behind", t, 0, y, mix, inner_mix[l], l + 1 < LAYERS ? before[l + 1] : after_all, h,
                  norms, xq, xd, xs);
        }
        P.add(draft, t, six("selector_hidden.weight") ? "draft_product6" : "draft_product", 8, 0, w,
              texel["selector_hidden.weight"], 64, 256, xq, xd, xs, gates);
        P.add(draft, t, "draft_scores", SHORT / 32, 0, head, head_at, xq, xd, WIDE, scores);
        P.add(draft, t, "draft_extra", 0, 1, head, head_at, ids, xq, xd, WIDE,
              scores + SHORT); // tag 1: as many as there are
    }
    D.embedding(Drafter::MASK, rows + N_EMBD);
    return P.err;
}

void GpuDrafts::start() {
    memcpy(K, D.K.p, RINGS * sizeof(uint16_t));
    memcpy(V, D.V.p, RINGS * sizeof(uint16_t));
    known_ids = 0;
}

void GpuDrafts::stop() {
    memcpy(D.K.p, K, RINGS * sizeof(uint16_t));
    memcpy(D.V.p, V, RINGS * sizeof(uint16_t));
}

const char* GpuDrafts::run(const Engine& e, int next, int count) {
    // The features of the last pass are there and no others, whatever is missing.
    const int from = std::max(D.have, e.pos), fresh = e.n - from;
    if (fresh > MOST) return "too many tokens at once for the draft model";
    auto turn = [](int p, float* to) {
        RopeN<64> r;
        r.set(p);
        memcpy(to, r.c, sizeof r.c);
        memcpy(to + 64, r.s, sizeof r.s);
    };
    if (fresh > 0) {
        where[0] = from;
        for (int i = 0; i < fresh; ++i) turn(from + i, read_angles + i * 128);
        for (int i = from; i < e.n; ++i) D.allow(e.history[i]);
        D.have = e.n;
        for (const auto& c : reading[fresh])
            if (!P.start(c, c.groups)) return P.err;
        if (!count) return P.finish() ? nullptr : P.err;
        P.hurry();
    }
    if (!count) return nullptr;
    const int rows_now = count + 1;
    where[1] = e.n;
    for (int i = 0; i < rows_now; ++i) turn(e.n + i, angles + i * 128);
    D.embedding(next, rows);
    const int extra = (int) D.extra_ids.size();
    std::copy(D.extra_ids.begin() + std::min(known_ids, extra), D.extra_ids.end(), ids + std::min(known_ids, extra));
    known_ids = extra;
    int programs = 0;
    for (const auto& c : drafting[rows_now]) {
        if (!P.start(c, c.tag ? size_t(extra) : c.groups)) return P.err;
        if (++programs % 16 == 0) P.hurry();
    }
    const double t = now_ms();
    if (!P.finish()) return P.err;
    wait_ms = now_ms() - t;
    D.choose_from(next, count, scores, WIDE, SHORT, gates);
    return nullptr;
}

} // namespace tridrake
