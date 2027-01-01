#include "cpu/engine.h"
#include "base/leave.h"
#include "base/cores.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace tridrake {

const char* const TAG_NAME[T_COUNT] = {"embed",        "hyper-down",  "hyper-mix",      "qkv",        "DeltaNet",
                                       "attention",    "mixer out",   "router",         "experts in", "experts out",
                                       "n-gram layer", "output head", "draft features", "draft body", "draft head"};

Engine::Engine(Model& m, int c, std::vector<int> cores, int qos, bool own_cache, int spin)
    : M(m), ctx(round_context(c)) {
    delta_state.alloc(size_t(30) * STATE_HEADS * DIM * DIM);
    conv_ring.alloc(size_t(N_LAYER) * RING * 8192);
    ngram_ring.alloc(RING * 8192);
    if (own_cache) cache.allocate(ctx); // else the NPU reader lends its own
    index_raw.alloc(size_t(10) * RING * DIM);
    index_pool.alloc(size_t(10) * (ctx / 4 + 1) * DIM);
    for (int i = 0; i < 2; ++i) {
        pend_key[i].alloc(size_t(30) * 8 * 16 * DIM);
        pend_delta[i].alloc(size_t(30) * 8 * STATE_HEADS * DIM);
        pend_decay[i].alloc(size_t(30) * 8 * STATE_HEADS);
    }
    streams.alloc(MAX_ROWS * N_STREAM * N_EMBD);
    stream_step.alloc(MAX_ROWS * 256);
    hc_low.alloc(MAX_ROWS * 320);
    mixed.alloc(MAX_ROWS * N_EMBD);
    mixed_bf16.alloc(MAX_ROWS * N_EMBD);
    qkv.alloc(MAX_ROWS * 8192);
    gate_z.alloc(MAX_ROWS * 4096);
    beta_alpha.alloc(MAX_ROWS * 64);
    sq.alloc(MAX_ROWS * 8192);
    sk.alloc(MAX_ROWS * 1024);
    siq.alloc(MAX_ROWS * 512);
    siq16.alloc(MAX_ROWS * 512);
    sik.alloc(MAX_ROWS * 128);
    router_logits.alloc(MAX_ROWS * N_EXPERT);
    expert_h.alloc(MAX_ROWS * N_ACTIVE * N_FF);
    shared_h.alloc(MAX_ROWS * N_FF);
    ngram_rows.alloc(MAX_ROWS * N_EMBD);
    ngram_file.alloc(MAX_ROWS * 16 * M.ngram.rb);
    ngram_out.alloc(MAX_ROWS * (8192 + N_EMBD));
    logits.alloc(size_t(MAX_ROWS) * N_VOCAB);
    tap_row.alloc(MAX_ROWS * N_EMBD);
    streams_q8.alloc(MAX_ROWS * STREAM_Q8_BYTES);
    hc_low_q8.alloc(MAX_ROWS * 34 * 8);
    mixed_q80.alloc(MAX_ROWS * 34 * 64);
    mixed_q8k.alloc(MAX_ROWS * Q8K_BYTES * 8);
    out_q80.alloc(MAX_ROWS * 34 * 128);
    qh.alloc(MAX_ROWS * N_ACTIVE * Q8K_BYTES * 2);
    shared_h_q80.alloc(MAX_ROWS * 34 * 16);
    features.alloc(MAX_ROWS * 5 * 8 * Q8K_BYTES);
    for (auto& x : pair_done) x = 0;
    for (auto& x : block_done) x = 0;
    team.spin = spin;
    io = std::thread([this] {
        SetThreadAffinityMask(GetCurrentThread(), tridrake::cores().helpers);
        uint32_t seen = 0;
        const uint64_t few = uint64_t(8 / tick_ms());
        for (;;) {
            for (;;) {
                const uint32_t b = io_bell.load();
                if (io_want.load(std::memory_order_seq_cst) != seen) break;
                team.wait_change(io_bell, b, io_sleepers);
                for (const uint64_t t0 = ticks();
                     team.spin && io_want.load(std::memory_order_acquire) == seen && ticks() - t0 < few;)
                    YieldProcessor();
            }
            if (quit) return;
            ++seen;
            fetch();
            io_ready.store(seen, std::memory_order_release);
            if (!team.spin) WakeByAddressAll(&io_ready);
        }
    });
    team.start(std::move(cores), qos, [this](Me& me) {
        if (other)
            (*other)(me);
        else
            pass(me);
    });
}

Engine::~Engine() {
    quit = true;
    io_want.fetch_add(1);
    ring_bell();
    io.join();
}

void Engine::reset() {
    n = n_pending = 0;
    memset(pick_floor, 0, sizeof pick_floor);
    history.clear();
    where = {};
    delta_state.zero();
    conv_ring.zero();
    ngram_ring.zero();
}

void Engine::ring_bell() {
    io_bell.fetch_add(1, std::memory_order_seq_cst);
    WakeByAddressAll(&io_bell);
}

void Engine::forward(const int* t, int rows, int logits_for, bool speculative_pass, int layers) {
    team.idle();
    pass_layers = layers;
    if (rows > room() || rows > MAX_ROWS || (speculative_pass && rows > MAX_SPECULATIVE)) {
        fprintf(stderr, "a pass of %d tokens at %d of %d does not fit\n", rows, n, ctx);
        leave(6);
    }
    reach(n + rows);
    wrote_from = std::min(wrote_from, n);
    R = rows;
    n_logits = logits_for;
    speculative = speculative_pass;
    pos = n;
    memcpy(tokens, t, rows * 4);
    where.extend(M.pictures, tokens, n, R);
    for (int r = 0; r < R; ++r) hash(r);
    ++passes;
    ++heads;
    io_t[0] = ticks();
    io_want.fetch_add(1, std::memory_order_seq_cst);
    ring_bell();
    team.run();
    wait_rows();
    if (!speculative) {
        n_pending = 0;
        history.insert(history.end(), tokens, tokens + R);
        n += R;
    }
}

void Engine::wait_rows() {
    for (;;) {
        uint32_t have = io_ready.load(std::memory_order_acquire);
        if (have == passes) return;
        if (!team.spin)
            WaitOnAddress(&io_ready, &have, sizeof have, INFINITE);
        else
            YieldProcessor();
    }
}

void Engine::preview(const int* future, int count, int layers, Buffer<float>& state) {
    // Current updates stay on this side. The other side is now disposable: the
    // previous pass was applied by forward(). Only catch-up can modify DeltaNet.
    const size_t size = size_t(layers - layers / 4) * STATE_HEADS * DIM * DIM;
    if (state.n != size) state.alloc(size);
    memcpy(state.p, delta_state.p, size * sizeof(float));
    std::swap(state.p, delta_state.p);
    std::swap(state.n, delta_state.n);
    const int old = n;
    commit(R);
    // KV, index rows and short rings are append-only over this horizon (<=14 rows).
    // Any rejected tail is overwritten before a real pass reads it.
    forward(future, count, 0, true, layers);
    team.idle();
    std::swap(state.p, delta_state.p);
    std::swap(state.n, delta_state.n);
    side ^= 1;
    n_pending = 0;
    history.resize(old);
    n = old;
    where.shorten(n);
    // Caller restores tokens, pos and R with passed() before the actual commit.
}

void Engine::reach(int rows) {
    if (rows <= cache.rows()) return;
    team.idle();
    if (more_rows && more_rows(rows)) return;
    more_rows = nullptr;
    cache.leave(ctx);
}

void Engine::commit(int k) {
    history.insert(history.end(), tokens, tokens + k);
    n += k;
    n_pending = k;
    side ^= 1;
}

Engine::Snap Engine::save() const {
    return {n,
            {delta_state.p, delta_state.p + delta_state.n},
            {conv_ring.p, conv_ring.p + conv_ring.n},
            {ngram_ring.p, ngram_ring.p + ngram_ring.n},
            {index_raw.p, index_raw.p + index_raw.n}};
}

void Engine::load(const Snap& s) {
    team.idle();
    n = pos = s.n;
    R = n_pending = 0;
    history.resize(n);
    where.shorten(n);
    memcpy(delta_state.p, s.delta_state.data(), delta_state.n * 4);
    memcpy(conv_ring.p, s.conv_ring.data(), conv_ring.n * 4);
    memcpy(ngram_ring.p, s.ngram_ring.data(), ngram_ring.n * 4);
    memcpy(index_raw.p, s.index_raw.data(), index_raw.n * 4);
}

void Engine::taken(const int* t, int count) {
    n = pos = count; // there is no last pass: its features and logits belong to another text
    R = n_pending = 0;
    history.assign(t, t + count);
    where = Positions(M.pictures, t, count);
    memset(pick_floor, 0, sizeof pick_floor);
}

// speed tests only: pretend t tokens are already in the context (random keys and values, so selection and paging behave as with real ones)
void Engine::pretend(int t) {
    uint32_t x = 1;
    auto rnd = [&] {
        x = x * 1664525 + 1013904223;
        return float(int32_t(x)) * 4e-10f;
    };
    t = std::min(t, ctx - 4096) & ~3;
    reach(t);
    for (size_t a = 0; a < 10; ++a) {
        for (int p = 0; p < t; ++p)
            for (int g = 0; g < N_KV_HEAD; ++g) {
                float x[HEAD_DIM];
                for (int i = 0; i < HEAD_DIM; ++i) x[i] = i % 8 ? x[i - 1] : rnd();
                cache.write((int) a, g, p, x, x);
            }
        for (size_t i = 0; i < size_t(t / 4) * DIM; ++i) index_pool[a * (ctx / 4 + 1) * DIM + i] = (f16) rnd();
    }
    history.assign(t, 1000);
    where = {};
    n = pos = t;
}

void Engine::passed(const int* t, int rows) {
    pos = n;
    R = rows;
    memcpy(tokens, t, rows * 4);
}

void Engine::accepted(int k) {
    history.insert(history.end(), tokens, tokens + k);
    n += k;
}

void Engine::side_job(const std::function<void(Me&)>& job) {
    team.idle();
    other = &job;
    team.run();
    team.idle();
    other = nullptr;
}

void Engine::pass(Me& me) {
    team.stage(
        me, T_EMBED, R * N_STREAM,
        [&](int u) {
            const int r = u / N_STREAM, c = u % N_STREAM;
            float* h = streams + (size_t(r) * N_STREAM + c) * N_EMBD;
            M.embedding(tokens[r], h);
            scale[r][c] = rms_scale(h, N_EMBD, NORM_EPS);
            for (int b = 0; b < 64; ++b) quant_block(r, c, b, M.L[0].hc_norm[0]);
            seal(r, c);
        },
        [] {});
    for (int l = 0; l < pass_layers; ++l) {
        const Layer& y = M.L[l];
        const float* after = l + 1 < N_LAYER ? M.L[l + 1].hc_norm[0] : M.headnorm;
        if (l == 1) ngram_layer(me);
        mixin(me, y.hc_down[0], y.hc_up[0], y.hc_norm[0],
              (y.sparse ? Q80 | BF : Q80) | (capture && l >= 20 && l <= 36 && l % 4 == 0 ? Q8K | FEAT : 0), 0, l);
        if (y.sparse)
            attention(me, l);
        else
            deltanet(me, l);
        out_stage(me, y.out, y.hc_norm[1], true, y.sparse ? "attn_output" : "linear_attn_out", l);
        mixin(me, y.hc_down[1], y.hc_up[1], y.hc_norm[1], Q80 | Q8K, 0, l);
        experts(me, l, after, l != 0);
    }
    if (!n_logits) return;
    if (me.t == 0) ring_bell(); // the n-gram reader wakes now, so it is ready when the next token is known
    head(me);
}

void Engine::score(const float* x, int rows, float* out) {
    const int had = R, wanted = n_logits;
    for (int at = 0; at < rows; at += R) {
        team.idle();
        R = n_logits = std::min(MAX_ROWS, rows - at);
        ++heads;
        const float* const from = x + size_t(at) * N_STREAM * N_EMBD;
        side_job([&](Me& me) {
            team.stage(
                me, T_EMBED, R * N_STREAM,
                [&](int u) {
                    const int r = u / N_STREAM, c = u % N_STREAM;
                    float* const h = streams + size_t(u) * N_EMBD;
                    std::copy_n(from + size_t(u) * N_EMBD, N_EMBD, h);
                    scale[r][c] = rms_scale(h, N_EMBD, NORM_EPS);
                    for (int b = 0; b < 64; ++b) quant_block(r, c, b, M.headnorm);
                    seal(r, c);
                },
                [] {});
            head(me);
        });
        std::copy_n(logits.p, size_t(R) * N_VOCAB, out + size_t(at) * N_VOCAB);
    }
    team.idle();
    R = had;
    n_logits = wanted;
}

void Engine::head(Me& me) {
    const int r0 = R - n_logits;
    const bool q8k = M.output.q8k;
    mixin(me, M.headdown, M.headup, M.headnorm, q8k ? Q8K : Q80, r0, -1);
    const uint8_t* x[MAX_ROWS];
    for (int r = 0; r < n_logits; ++r)
        x[r] = q8k ? mixed_q8k + (r0 + r) * 8 * Q8K_BYTES : mixed_q80 + (r0 + r) * 64 * Q80_BYTES;
    team.stage(
        me, T_HEAD, N_VOCAB / 16,
        [&](int u) {
            if (me.stamp != heads) {
                me.stamp = heads;
                for (int r = 0; r < n_logits; ++r) me.best[r] = -INFINITY;
            }
            mul(M.output, M.output.p + size_t(u) * 16 * M.output.rb, 16, x, n_logits, logits + u * 16, N_VOCAB);
            for (int r = 0; r < n_logits; ++r) {
                const float* o = logits + size_t(r) * N_VOCAB + u * 16;
                for (int i = 0; i < 16; ++i)
                    if (o[i] > me.best[r] || (o[i] == me.best[r] && u * 16 + i < me.arg[r])) {
                        me.best[r] = o[i];
                        me.arg[r] = u * 16 + i;
                    }
            }
        },
        [&] {
            for (int r = 0; r < n_logits; ++r) {
                nextv[r] = -INFINITY;
                next[r] = 0;
                for (int t = 0; t < team.T; ++t) {
                    const Me& o = team.me[t];
                    if (o.stamp == heads && (o.best[r] > nextv[r] || (o.best[r] == nextv[r] && o.arg[r] < next[r]))) {
                        nextv[r] = o.best[r];
                        next[r] = o.arg[r];
                    }
                }
            }
            if (tap) tap("result_output", -1, logits.p, N_VOCAB);
        });
}

} // namespace tridrake
