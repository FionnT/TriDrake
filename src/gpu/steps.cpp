#include "gpu/steps.h"
#include "base/clock.h"
#include "math/rope.h"
#include <algorithm>
#include <cstring>

namespace tridrake {

static constexpr size_t CONV = DeviceState::CONV, RING = 64, DIM = DeviceState::DIM, HEADS = DeviceState::HEADS;
static constexpr size_t ROUTER = size_t(N_EXPERT) * N_EMBD;
static constexpr int PICKS = N_PICK, PARTS = 16, LONGEST = (PICKS * BLOCK + 3 + PARTS - 1) / PARTS;

const char* GpuSteps::open(ggml_backend_dev_t dev) {
    std::string experts;
    const auto options = formats(experts);
    if (options.empty() || options.size() > 2) return "the matrices have more forms than the programs for writing take";
    if (const char* e = P.open(dev, options, experts)) return e;
    constexpr size_t T = MOST;
    now = P.take<int>(16);
    embedding = P.take<float>(T * N_EMBD);
    ngram = P.take<float>(T * N_EMBD);
    piece_value = P.take<float>(T * PIECES);
    piece_best = P.take<int>(T * PIECES);
    angles = P.take<float>(T * 64);
    block_angles = P.take<float>(2 * 64);
    out = P.take<float>(T * N_VOCAB);
    mixed = P.take<float>(FEATURES * T * N_EMBD);
    ring = P.take<float>(N_LAYER * RING * CONV);
    ngram_ring = P.take<float>(RING * CONV);
    index_ring = P.take<float>(N_SPARSE * RING * DIM);
    streams = P.take<float>(T * N_STREAM * N_EMBD);
    hq = P.take<uint32_t>(T * 256 * 8);
    hd = P.take<float>(T * 256);
    hs = P.take<float>(T * 256);
    parts = P.take<float>(T * 16 * 288);
    norm = P.take<float>(T * N_STREAM);
    lq = P.take<uint32_t>(T * 64);
    ld = P.take<float>(T * 8);
    x = P.take<float>(T * N_EMBD);
    xq = P.take<uint32_t>(T * 64 * 8);
    xd = P.take<float>(T * 64);
    xs = P.take<float>(T * 64);
    inject = P.take<float>(T * N_STREAM);
    y = P.take<float>(T * CONV);
    z = P.take<float>(T * 4096);
    ba = P.take<float>(T * 64);
    q = P.take<float>(T * 16 * 256);
    terms = P.take<float>(HEADS * T * TERMS);
    ks = P.take<float>(size_t(N_LAYER) * KEPT * 16 * DIM);
    ds = P.take<float>(size_t(N_LAYER) * KEPT * HEADS * DIM);
    as = P.take<float>(size_t(N_LAYER) * KEPT * HEADS);
    oq = P.take<uint32_t>(T * 128 * 8);
    od = P.take<float>(T * 128);
    os = P.take<float>(T * 128);
    scores = P.take<float>(T * N_EXPERT);
    shared_weight = P.take<float>(T);
    ids = P.take<int>(N_LAYER * T * N_ACTIVE);
    share = P.take<float>(T * N_ACTIVE);
    work = P.take<int>(64 + T * N_ACTIVE * T);
    eq = P.take<uint32_t>(T * 9 * 16 * 8);
    ed = P.take<float>(T * 9 * 16);
    es = P.take<float>(T * 9 * 16);
    qg = P.take<float>(T * CONV);
    kv = P.take<float>(T * 1024);
    iq = P.take<float>(T * 512);
    ik = P.take<float>(T * DIM);
    iq16 = P.take<uint16_t>(T * 512);
    fits = P.take<float>(T * (S.most / BLOCK + 64));
    picks = P.take<int>(T * PICKS);
    fit = P.take<float>(T * 2 * PARTS * LONGEST * 8);
    top = P.take<float>(T * 2 * PARTS * 8);
    sums = P.take<float>(T * 2 * PARTS * 8 * HEAD_DIM);
    shares = P.take<float>(T * 2 * PARTS * 8);
    ngram_in = P.take<float>(T * 10240);
    gated = P.take<float>(T * CONV);
    if (halved && (routers = P.take<uint16_t>(N_LAYER * ROUTER)))
        for (int l = first; l < N_LAYER; ++l) {
            const auto* x = (const uint32_t*) W.get(l, "ffn_gate_inp.weight")->data;
            for (size_t i = 0; i < ROUTER; ++i) routers[l * ROUTER + i] = uint16_t(x[i] >> 16);
        }
    for (int t = 1; t <= MOST && !P.err; ++t) sequence(t);
    for (int l = first; l < N_LAYER && !P.err; ++l)
        if (!is_sparse(l))
            P.add(settle, 1, "settle", 512, ALWAYS, S.delta[l]->data, now, ks + size_t(l) * KEPT * 16 * DIM,
                  ds + size_t(l) * KEPT * HEADS * DIM, as + size_t(l) * KEPT * HEADS);
    return P.err;
}

// a weight's memory is its layer's, and it begins at this texel
static std::pair<const void*, size_t> memory_of(const ggml_tensor* t) {
    return {ggml_backend_buffer_get_base(t->buffer), ggml_backend_buffer_get_size(t->buffer)};
}

static int texel_of(const ggml_tensor* t) {
    return int(((const char*) t->data - (const char*) memory_of(t).first) / 16);
}

std::pair<Programs::Image, int> GpuSteps::head() const {
    const ggml_tensor* t = W.get("output.weight");
    const auto [base, size] = memory_of(t);
    return {const_cast<Programs&>(P).image(base, size), texel_of(t)};
}

void GpuSteps::leaving(int from, int to) {
    P.finish();
    for (int l = from; l < to; ++l) {
        const auto [base, bytes] = W.memory(l);
        gone.push_back({l, base, bytes});
        P.forget(base);
    }
}

const char* GpuSteps::returned() {
    std::vector<Programs::Move> moves;
    for (const Gone& g : gone) {
        const auto [base, bytes] = W.memory(g.layer);
        if (bytes != g.bytes) return "a layer's weights came back with another size";
        moves.push_back({g.was, bytes, base});
    }
    gone.clear();
    P.moved(moves);
    return P.err;
}

// Tiles of 4 bits are Q4_K for the library, or Q4_0 without a minimum. Outside the experts there is only one of the two (Model::minimums).
static bool four_bits(const ggml_tensor* t) {
    return t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q4_0;
}

// 32-bit numbers that hold only 16: Tiiny's router was made as BF16
static bool half_empty(const ggml_tensor* t) {
    if (!t || t->type != GGML_TYPE_F32 || (size_t) ggml_nelements(t) != ROUTER) return false;
    const auto* x = (const uint32_t*) t->data;
    uint32_t low = 0;
    for (size_t i = 0; i < ROUTER; ++i) low |= x[i];
    return !(low & 0xffff);
}

// the matrices that DENSE in writer.cl is about
static constexpr const char* DENSE[] = {"attn_q.weight",         "attn_k.weight",        "attn_v.weight",
                                        "attn_output.weight",    "attn_qkv.weight",      "attn_gate.weight",
                                        "ssm_beta_alpha.weight", "ssm_out.weight",       "ffn_gate_shexp.weight",
                                        "ffn_up_shexp.weight",   "ffn_down_shexp.weight"};

// of tiles, as writer.cl calls them: 40 and 41 are 4 bits without a minimum
int GpuSteps::bits_of(const ggml_tensor* t) const {
    return t->type == GGML_TYPE_Q2_K   ? 2
           : t->type == GGML_TYPE_Q3_K ? 3
           : t->type == GGML_TYPE_Q4_K ? 4
           : t->type == GGML_TYPE_Q4_0 ? (W.pairs(t) ? 41 : 40)
           : t->type == GGML_TYPE_Q5_K ? 5
           : t->type == GGML_TYPE_Q6_K ? 6
           : t->type == GGML_TYPE_Q8_0 ? 8
                                       : 0;
}

// the DENSE that this one of those matrices needs
int GpuSteps::form_of(const ggml_tensor* t) const {
    return four_bits(t) ? bits_of(t) : 8;
}

const char* GpuSteps::program(const std::string& name) {
    return names.insert(name).first->c_str();
}

std::vector<std::string> GpuSteps::formats(std::string& lines) {
    bool experts8 = false, halves = true, apart = false;
    std::set<std::string> experts;
    for (int l = first; l < N_LAYER; ++l) {
        for (const char* name : DENSE)
            if (const ggml_tensor* t = W.get(l, name)) forms.insert(form_of(t));
        if (const ggml_tensor *qkv = W.get(l, "attn_qkv.weight"), *ba = W.get(l, "ssm_beta_alpha.weight"); qkv && ba)
            apart |= form_of(qkv) != form_of(ba);
        halves = halves && half_empty(W.get(l, "ffn_gate_inp.weight"));
        const ggml_tensor *gate = W.get(l, "ffn_gate_exps.weight"), *up = W.get(l, "ffn_up_exps.weight"),
                          *down = W.get(l, "ffn_down_exps.weight");
        if (!gate || !up || !down) continue; // sequence() reports it
        const int g = bits_of(gate), u = bits_of(up), d = bits_of(down);
        if (!g || !u || !d) continue;
        experts8 |= g == 8 || u == 8 || d == 8;
        experts.insert(g == u ? "EXPERT_UP(" + std::to_string(g) + ")\n"
                              : "EXPERT_UP_MIXED(" + std::to_string(g) + ", " + std::to_string(u) + ")\n");
        experts.insert("EXPERT_DOWN(" + std::to_string(d) + ")\n");
    }
    lines = "\n";
    for (const std::string& line : experts) lines += line;
    std::string rest;
    if (const ggml_tensor* t = W.get("output.weight"); t && t->type != GGML_TYPE_Q6_K)
        rest = " -DHEAD=" + std::to_string(four_bits(t) ? bits_of(t) : 8);
    if (halves) rest += " -DROUTER16";
    halved = halves;
    if (experts8) rest += " -DEXPERT8";
    if (apart) rest += " -DBETA_ALPHA";
    std::vector<std::string> sets;
    for (int form : forms) sets.push_back(" -DDENSE=" + std::to_string(form) + rest);
    return sets;
}

// all programs of a step, in order
void GpuSteps::sequence(int T) {
    auto image = [&](const ggml_tensor* t) {
        const auto [base, size] = memory_of(t);
        return P.image(base, size);
    };
    auto get = [&](int l, const char* name) -> const ggml_tensor* {
        const ggml_tensor* t = l < 0 ? W.get(name) : W.get(l, name);
        if (t) return t;
        P.fail("a weight is missing", name);
        return W.get("output.weight");
    };
    auto data = [&](int l, const char* name) {
        return (const void*) get(l, name)->data;
    };
    // Programs that take one token per workgroup are the same for every step. One variant is enough, and the compiler made a slow one of another.
    auto add = [&](const char* name, size_t groups, When when, const auto&... args) {
        const bool single = !strcmp(name, "best");
        P.add(steps[T], single ? 1 : T, name, groups, when, args...);
    };
    const void* first_norm = data(first, "hc_attn_norm.weight");
    if (first)
        add("resume_streams", 64 * T, ALWAYS, streams, first_norm, hq, hd, hs);
    else
        add("begin", 64 * T, ALWAYS, embedding, streams, first_norm, hq, hd, hs);
    for (int l = first; l < N_LAYER && !P.err; ++l) {
        if (l == 1) {
            add("ngram_in", 2560, NGRAM, data(1, "ple_key.weight"), data(1, "ple_value.weight"), ngram, ngram_in);
            add("ngram_gate", 4 * T, ALWAYS, ngram_in, streams, hs, data(1, "ple_norm_key.weight"),
                data(1, "ple_norm_query.weight"), data(1, "ple_norm_conv.weight"), now, ngram_ring, gated);
            add("ngram_out", 64 * T, ALWAYS, ngram_ring, data(1, "ple_conv1d.weight"), gated, now, streams,
                data(1, "hc_attn_norm.weight"), hq, hd, hs);
        }
        const Programs::Image w = image(get(l, "hc_attn_up.weight"));
        auto tiles = [&](const char* name) {
            return texel_of(get(l, name));
        };
        // Before a program that multiplies with one of DENSE. All that it takes have the same number of bits (DeviceWeights).
        auto set_for = [&](const char* name) {
            P.set = (int) std::distance(forms.begin(), forms.find(form_of(get(l, name))));
        };
        const void *attn_norm = data(l, "hc_attn_norm.weight"), *ffn_norm = data(l, "hc_ffn_norm.weight"),
                   *next_norm =
                       l + 1 < N_LAYER ? data(l + 1, "hc_attn_norm.weight") : data(-1, "output_hc_norm.weight");
        float* const in = l >= 20 && l % 4 == 0 ? mixed + size_t(l - 20) / 4 * MOST * N_EMBD : x;

        add("down", 9 * 16, ALWAYS, w, tiles("hc_attn_down_inject.weight"), hq, hd, parts);
        add("gates", 9, ALWAYS, parts, hs, norm, lq, ld, inject);
        add("up", 64, ALWAYS, w, tiles("hc_attn_up.weight"), norm, lq, ld, streams, attn_norm, in, xq, xd, xs);
        if (is_sparse(l)) {
            const int a = l / 4, stride = S.most / BLOCK + 64;
            const Programs::Movable keys{&S.keys[a]}, values{&S.values[a]};
            set_for("attn_q.weight");
            add("attention_in", 288 + 160, ALWAYS, w, tiles("attn_q.weight"), tiles("attn_k.weight"),
                tiles("attn_v.weight"), xq, xd, data(l, "indexer.q_proj.weight"), data(l, "indexer.k_proj.weight"), in,
                qg, kv, iq, ik);
            P.set = 0;
            add("attention_ready", 20, ALWAYS, qg, kv, iq, ik, data(l, "attn_q_norm.weight"),
                data(l, "attn_k_norm.weight"), data(l, "indexer.q_norm.weight"), data(l, "indexer.k_norm.weight"), now,
                angles, block_angles, q, keys, values, index_ring + a * RING * DIM, S.index[a]->data, iq16);
            add("score", 0, SCORING, iq16, S.index[a]->data, now, stride, fits);
            add("pick", T, CHOOSING, fits, now, stride, picks);
            add("attend", T * 2 * PARTS, ALWAYS, q, keys, picks, now, fit, top);
            add("collect", T * 2 * PARTS, ALWAYS, fit, top, values, picks, now, sums, shares);
            add("attention_out", T * 16, ALWAYS, sums, shares, qg, oq, od);
            set_for("attn_output.weight");
            add("output", 64, ALWAYS, w, tiles("attn_output.weight"), oq, od, os, 0, inject, streams, ffn_norm, hq, hd,
                hs);
        } else {
            float *k2 = ks + size_t(l) * KEPT * 16 * DIM, *d2 = ds + size_t(l) * KEPT * HEADS * DIM,
                  *a2 = as + size_t(l) * KEPT * HEADS;
            const bool apart = form_of(get(l, "attn_qkv.weight")) != form_of(get(l, "ssm_beta_alpha.weight"));
            set_for("attn_qkv.weight");
            add("qkv", apart ? 384 : 386, ALWAYS, w, tiles("attn_qkv.weight"), tiles("attn_gate.weight"),
                tiles("ssm_beta_alpha.weight"), xq, xd, ring + size_t(l) * RING * CONV, data(l, "ssm_conv1d.weight"),
                now, y, z, ba);
            if (apart) {
                set_for("ssm_beta_alpha.weight");
                add("beta_alpha", 2, ALWAYS, w, tiles("ssm_beta_alpha.weight"), xq, xd, ba);
            }
            P.set = 0;
            add("units", 16, ALWAYS, y, now, ba, data(l, "ssm_dt.bias"), data(l, "ssm_a"), q, k2, a2, terms);
            add("recur", 128, ALWAYS, S.delta[l]->data, now, k2, d2, a2, terms, q, y, z, data(l, "ssm_norm.weight"), oq,
                od, os);
            set_for("ssm_out.weight");
            add("output", 64, ALWAYS, w, tiles("ssm_out.weight"), oq, od, os, 1, inject, streams, ffn_norm, hq, hd, hs);
        }
        P.set = 0;
        add("down", 9 * 16, ALWAYS, w, tiles("hc_ffn_down_inject.weight"), hq, hd, parts);
        add("gates", 9, ALWAYS, parts, hs, norm, lq, ld, inject);
        add("up", 64, ALWAYS, w, tiles("hc_ffn_up.weight"), norm, lq, ld, streams, ffn_norm, x, xq, xd, xs);
        add("route", 65, ALWAYS, routers ? (const void*) (routers + l * ROUTER) : data(l, "ffn_gate_inp.weight"),
            data(l, "ffn_gate_inp_shexp.weight"), x, scores, shared_weight);
        add("best", T, ALWAYS, scores, ids + l * MOST * N_ACTIVE, share);
        add("share_out", 1, ALWAYS, ids + l * MOST * N_ACTIVE, work);
        const int gate = bits_of(get(l, "ffn_gate_exps.weight")), up = bits_of(get(l, "ffn_up_exps.weight")),
                  down = bits_of(get(l, "ffn_down_exps.weight"));
        if (!gate || !up || !down) {
            P.fail("the experts have a format that the programs for writing do not know", "");
            return;
        }
        set_for("ffn_gate_shexp.weight");
        add(program("expert_up_" + std::to_string(gate) + "_" + std::to_string(up)), (T * 8 + 1) * 16, ALWAYS, w,
            tiles("ffn_gate_exps.weight"), tiles("ffn_up_exps.weight"), tiles("ffn_gate_shexp.weight"),
            tiles("ffn_up_shexp.weight"), xq, xd, xs, work, eq, ed, es);
        set_for("ffn_down_shexp.weight");
        add(program("expert_down_" + std::to_string(down)), 64, ALWAYS, w, tiles("ffn_down_exps.weight"),
            tiles("ffn_down_shexp.weight"), eq, ed, es, work, share, shared_weight, inject, streams, next_norm, hq, hd,
            hs);
        P.set = 0;
    }
    if (P.err) return;
    const Programs::Image w = image(get(-1, "output.weight"));
    auto tiles = [&](const char* name) {
        return texel_of(get(-1, name));
    };
    add("down", 8 * 16, ALWAYS, w, tiles("output_hc_down.weight"), hq, hd, parts);
    add("gates", 8, ALWAYS, parts, hs, norm, lq, ld, inject); // no layer follows that would need `inject`
    add("up", 64, ALWAYS, w, tiles("output_hc_up.weight"), norm, lq, ld, streams, data(-1, "output_hc_norm.weight"), x,
        xq, xd, xs);
    add("head", N_VOCAB / 32, ALWAYS, w, tiles("output.weight"), xq, xd, out);
    add("winner", T * PIECES, ALWAYS, out, piece_value, piece_best);
}

int GpuSteps::best(int row) const {
    const float* v = piece_value + row * PIECES;
    return piece_best[row * PIECES + (std::max_element(v, v + PIECES) - v)];
}

// [channel][token] of the reader to [position][channel], and back
static void turn_history(ggml_tensor* t, int n, float* ring, bool back) {
    auto* s = (float*) t->data;
    const int tokens = (int) t->ne[0], channels = (int) t->ne[1];
    for (int k = 0; k < tokens; ++k) {
        float* r = ring + size_t((n - tokens + k) & (RING - 1)) * channels;
        for (int c = 0; c < channels; ++c)
            if (back)
                s[size_t(c) * tokens + k] = r[c];
            else
                r[c] = s[size_t(c) * tokens + k];
    }
}

void GpuSteps::wake() {
    P.start(steps[1].back(), steps[1].back().groups); // the most likely token of scores that nobody asks for
    P.hurry();
}

void GpuSteps::start(int tokens) {
    n = origin = tokens;
    held = 0;
    for (int l = first; l < N_LAYER; ++l)
        if (!is_sparse(l)) turn_history(S.conv[l], n, ring + size_t(l) * RING * CONV, false);
    if (!first) turn_history(S.ngram, n, ngram_ring, false);
    for (int a = first / 4; a < N_SPARSE; ++a)
        for (int p = n / BLOCK * BLOCK; p < n; ++p)
            memcpy(index_ring + (a * RING + (p & (RING - 1))) * DIM,
                   (const float*) S.index_raw[a]->data + size_t(p % BLOCK) * DIM, DIM * sizeof(float));
}

const char* GpuSteps::stop() {
    now[0] = n;
    now[1] = n - origin;
    now[2] = held;
    if (held < n - origin)
        for (const auto& c : settle) P.start(c, c.groups);
    if (!P.finish() || P.err) return P.err;
    origin = n;
    held = 0;
    for (int l = first; l < N_LAYER; ++l)
        if (!is_sparse(l)) turn_history(S.conv[l], n, ring + size_t(l) * RING * CONV, true);
    if (!first) turn_history(S.ngram, n, ngram_ring, true);
    for (int a = first / 4; a < N_SPARSE; ++a)
        for (int p = n / BLOCK * BLOCK; p < n; ++p)
            memcpy((float*) S.index_raw[a]->data + size_t(p % BLOCK) * DIM,
                   index_ring + (a * RING + (p & (RING - 1))) * DIM, DIM * sizeof(float));
    return nullptr;
}

const char* GpuSteps::run(int k, const Positions& where, const std::function<void()>& rows,
                          const std::function<void()>& overlap) {
    if (k < 1 || k > MOST || n + k > S.rows) return "a step that does not fit";
    const double t0 = now_ms();
    // the states in memory must be those of the first token's base, see base_of() in writer.cl. A step moves it by one block at most
    const int base = std::max((n - origin) / GRID - 1, 0) * GRID;
    if (held != base && held != base - GRID) return "the states do not belong to this token";
    now[0] = n;
    now[1] = n - origin;
    now[2] = held < base;
    Rope rope;
    auto put = [&](int p, float* to) {
        rope.set(where.at(p));
        memcpy(to, rope.c, sizeof rope.c);
        memcpy(to + 32, rope.s, sizeof rope.s);
    };
    int blocks = 0;
    for (int i = 0; i < k; ++i) {
        put(n + i, angles + i * 64);
        if ((n + i) % BLOCK == BLOCK - 1) put(n + i - (BLOCK - 1), block_angles + blocks++ * 64);
    }
    const int seen = (n + k) / BLOCK;
    programs = 0;
    for (const auto& c : steps[k]) {
        if ((c.tag == CHOOSING || c.tag == SCORING) && seen <= PICKS) continue;
        if (c.tag == NGRAM && rows) {
            P.hurry();
            rows();
        }
        if (!P.start(c, c.tag == SCORING ? size_t(seen + 63) / 64 : c.groups)) return P.err;
        if (++programs % 32 == 0) P.hurry(); // it begins while the rest is still being sent
    }
    const double t1 = now_ms();
    if (overlap) {
        P.hurry();
        overlap(); // independent CPU work while the device verifies this pass
    }
    if (!P.finish()) return P.err;
    send_ms = t1 - t0;
    wait_ms = now_ms() - t1;
    held = base;
    return nullptr;
}

void GpuSteps::commit(int k) {
    n += k;
}

} // namespace tridrake
