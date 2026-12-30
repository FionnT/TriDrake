#include "accel/partial_reader.h"
#include "base/leave.h"
#include "base/parallel.h"
#include "npu/part.h"
#include <algorithm>
#include <cstring>
#include <thread>

namespace tridrake {

// ms per token and layer: the CPU as measured with this model (139 tokens per second for all 40 layers), the NPU as in room.cpp
constexpr double CPU_LAYER_MS = 0.18, NPU_LAYER_MS = 0.0295;

// the engine keeps a convolution's history as [position % RING][channel], the reader as [channel][token]
static void unpack_history(const ggml_tensor* t, int n, float* ring) {
    const auto* from = (const float*) t->data;
    const int tokens = (int) t->ne[0], channels = (int) t->ne[1];
    for (int k = 0; k < tokens; ++k) {
        float* o = ring + size_t((n - tokens + k) & (Engine::RING - 1)) * channels;
        for (int c = 0; c < channels; ++c) o[c] = from[size_t(c) * tokens + k];
    }
}

static void pack_history(const float* ring, int n, ggml_tensor* t) {
    auto* to = (float*) t->data;
    const int tokens = (int) t->ne[0], channels = (int) t->ne[1];
    for (int k = 0; k < tokens; ++k) {
        const float* from = ring + size_t((n - tokens + k) & (Engine::RING - 1)) * channels;
        for (int c = 0; c < channels; ++c) to[size_t(c) * tokens + k] = from[c];
    }
}

PartialReader::PartialReader(int cpu_layers) : Reader("NPU and CPU"), cpu_layers(std::clamp(cpu_layers, 2, N_LAYER - 1)) {}

Reader::Cost PartialReader::cost() const {
    // the CPU reads its layers and the NPU the others at the same time: the slower of the two counts
    return {400, std::max(cpu_layers * CPU_LAYER_MS, (N_LAYER - cpu_layers) * NPU_LAYER_MS)};
}

bool PartialReader::open(const char*, int ctx, Model& M) {
    ggml_log_set(Session::message, nullptr);
    model = &M;
    const double t = now_ms();
    const int most = round_context(ctx);
    part = std::make_unique<NpuPart>(N_LAYER, nullptr, cpu_layers);
    if (const char* s = part->open(M, most, most, session)) {
        part->close();
        part.reset();
        return fail(s);
    }
    load_ms = now_ms() - t;
    // the CPU uses the NPU's copy of the experts of its layers, as in GraphReader. Its own layers get tiles of their own (Model::tile_here).
    if (!M.share(part->weights.experts(), cpu_layers, N_LAYER))
        return fail("the experts in the NPU's memory are not laid out as expected");
    batch = std::min(BATCH, part->most());
    start_up([this] { bring_up(); });
    engine_works(false);
    return true;
}

void PartialReader::bring_up() {
    const double t = now_ms();
    if (const char* s = part->bring_up(false)) return failed_to_start(s);
    buffers += part->buffers;
    map_ms = now_ms() - t;
    clear();
    ready_at = now_ms();
    stage.store(READY, std::memory_order_release);
}

void PartialReader::close() {
    wait();
    stage = STARTING;
    session.stop();
    if (part) part->close();
}

void PartialReader::clear() {
    Session::Use use(session);
    if (part) part->state.clear();
    seen.clear();
    featn = 0;
    synced = 0;
}

// n tokens of the text from pos on: the CPU takes them through its layers, the NPU through the rest, both at the same time.
// In chunks of CHUNK tokens: while the NPU reads chunk j the CPU reads its layers of chunk j+1, which do not depend on the NPU. The CPU is the
// slower one here (13 layers at 0.21 ms against 27 at 0.03), so the NPU's pass hides behind the CPU's.
// Measured on 4096 tokens, ctx 4608, as the ratio of this read to the CPU-only read in the same process (the machine drifts, the ratio does not):
// whole batch 0.469, 128 0.419, 256 0.445, 512 0.450, two runs each. Chunks of 32 are far worse (0.575): each graph makes the NPU read its
// 12.9 GB of weights again, which is about 180 ms, so the chunks must stay large. 128 is the best of these.
bool PartialReader::step(const std::vector<int>& all, int pos, int n, int features) {
    if (const char* s = part->trouble()) return fail(s);
    if (!eng) return fail("no engine");
    leave_if_asked("reading");
    Engine& e = *eng;
    constexpr int CHUNK = 128; // the CPU's pass; the NPU's graph is not much slower for it than for the whole batch, and the wait at the end is short
    const int chunk = std::min(CHUNK, n);
    const size_t stride = size_t(chunk) * N_STREAM * N_EMBD;
    const int left = (int) all.size() - pos - n;
    const bool capture = e.capture;
    e.capture = false; // the NPU keeps the features of the last tokens: its layers are the ones the drafter reads them from
    flow.resize(std::max(flow.size(), 2 * stride));
    std::thread cpu;
    auto prefix = [&](int at, int k) {
        float* const to = flow.data() + size_t((at / CHUNK) & 1) * stride;
        cpu = std::thread([&e, &all, to, pos, at, k, layers = cpu_layers] {
            for (int r = 0; r < k; r += Engine::MAX_ROWS) {
                const int m = std::min(Engine::MAX_ROWS, k - r);
                e.forward(all.data() + pos + at + r, m, 0, false, layers);
                memcpy(to + size_t(r) * N_STREAM * N_EMBD, e.streams.p, size_t(m) * N_STREAM * N_EMBD * sizeof(float));
            }
        });
    };
    prefix(0, std::min(CHUNK, n));
    const bool trace = getenv("TRIDRAKE_TRACE") != nullptr;
    for (int at = 0; at < n;) {
        const int k = std::min(CHUNK, n - at), next = at + k;
        const bool last = next == n;
        const double t0 = now_ms();
        cpu.join(); // the NPU takes this chunk from the streams the CPU has left
        const double t1 = now_ms();
        if (next < n) prefix(next, std::min(CHUNK, n - next));
        LayerGraph::Batch b;
        b.pos = pos + at;
        b.n = k;
        b.streams = flow.data() + size_t((at / CHUNK) & 1) * stride;
        b.logits = last && !left ? 1 : 0;
        const char* s = part->run(b, {feat, &logits, last ? features : 0});
        if (trace) fprintf(stderr, "  chunk at %d, %d tokens: waited for the CPU %.0f ms, NPU %.0f ms\n", b.pos, k, t1 - t0, now_ms() - t1);
        if (s) {
            if (cpu.joinable()) cpu.join();
            e.capture = capture;
            return fail(s);
        }
        at = next;
    }
    if (cpu.joinable()) cpu.join();
    e.capture = capture;
    return true;
}

// the state of the part's layers, into the engine. The engine has the state of its own layers already: it read them.
void PartialReader::hand_over(Engine& e) {
    const int n = (int) seen.size();
    DeviceState& s = part->state;
    e.team.idle();
    std::vector<std::function<void()>> work;
    bytes = 0;
    for (int l = cpu_layers; l < N_LAYER; ++l) {
        const int a = l / 4;
        if (!is_sparse(l)) {
            const size_t size = ggml_nbytes(s.delta[l]);
            bytes += size + ggml_nbytes(s.conv[l]);
            work.push_back([&e, &s, l, a, size] { memcpy(e.delta_state + (l - a) * (size / 4), s.delta[l]->data, size); });
            work.push_back([&e, &s, l, n] {
                unpack_history(s.conv[l], n, e.conv_ring + size_t(l) * Engine::RING * DeviceState::CONV);
            });
            continue;
        }
        const size_t finished = size_t(n / BLOCK) * Engine::DIM * sizeof(f16);
        bytes += finished;
        work.push_back([&e, &s, a, n, finished] {
            memcpy(e.index_pool + size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM, s.index[a]->data, finished);
            for (int p = n / BLOCK * BLOCK; p < n; ++p)
                memcpy(e.index_raw + (size_t(a) * Engine::RING + (p & (Engine::RING - 1))) * Engine::DIM,
                       (const float*) s.index_raw[a]->data + size_t(p % BLOCK) * Engine::DIM, Engine::DIM * sizeof(float));
        });
        // the rows before `synced` are the same in both: they were copied over once
        if (n > synced) {
            const int from = synced;
            bytes += 2 * size_t(n - from) * KvCache::ROW_BYTES;
            work.push_back([&e, &s, a, from, n] {
                memcpy(e.cache.key(a, 0, 0) + size_t(from) * KvCache::ROW_BYTES,
                       (const uint8_t*) s.keys[a]->data + size_t(from) * KvCache::ROW_BYTES, size_t(n - from) * KvCache::ROW_BYTES);
            });
            work.push_back([&e, &s, a, from, n] {
                memcpy(e.cache.value(a, 0, 0) + size_t(from) * KvCache::ROW_BYTES,
                       (const uint8_t*) s.values[a]->data + size_t(from) * KvCache::ROW_BYTES, size_t(n - from) * KvCache::ROW_BYTES);
            });
        }
    }
    in_parallel(work);
    synced = std::max(synced, n);
    user = &e;
    // not INT_MAX: the engine and the reader hold one state between them, so the engine must take it over before it reads again (PromptReader)
    e.wrote_from = 0;
}

// This works too if the reader has failed after the read: what it has read is not touched by that.
bool PartialReader::give(Engine& e, Drafter* d) {
    Session::Use use(session);
    const int n = (int) seen.size();
    if (n < 1 || n > e.ctx || n > part->state.rows) return fail("the text does not fit into the engine's context");
    if (logits.empty()) return fail("no logits");
    double t = now_ms();
    save_ms = 0;
    hand_over(e);
    memcpy(e.logits.p, logits.data(), N_VOCAB * sizeof(float));
    e.next[0] = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    e.nextv[0] = logits[e.next[0]];
    fill_ms = now_ms() - t;
    t = now_ms();
    if (d) give_features(*d);
    draft_ms = now_ms() - t;
    return true;
}

bool PartialReader::take(Engine& e) {
    Session::Use use(session);
    const int n = e.n;
    if (!ready()) return false;
    if (n < 1) { // an empty conversation: nothing to take over
        clear();
        user = &e;
        e.wrote_from = INT_MAX;
        return true;
    }
    if (n > part->state.rows) return fail("the text does not fit into the cache of the NPU");
    const double t = now_ms();
    e.settle(N_LAYER);
    DeviceState& s = part->state;
    const int from = std::min(synced, n);
    std::vector<std::function<void()>> work;
    for (int l = cpu_layers; l < N_LAYER; ++l) {
        const int a = l / 4;
        if (!is_sparse(l)) {
            const size_t size = ggml_nbytes(s.delta[l]);
            work.push_back([&e, &s, l, a, size] { memcpy(s.delta[l]->data, e.delta_state + (l - a) * (size / 4), size); });
            work.push_back([&e, &s, l, n] { pack_history(e.conv_ring + size_t(l) * Engine::RING * DeviceState::CONV, n, s.conv[l]); });
            continue;
        }
        work.push_back([&e, &s, a, n] {
            memcpy(s.index[a]->data, e.index_pool + size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM,
                   size_t(n / BLOCK) * Engine::DIM * sizeof(f16));
            for (int p = n / BLOCK * BLOCK; p < n; ++p)
                memcpy((float*) s.index_raw[a]->data + size_t(p % BLOCK) * Engine::DIM,
                       e.index_raw + (size_t(a) * Engine::RING + (p & (Engine::RING - 1))) * Engine::DIM, Engine::DIM * sizeof(float));
        });
        if (n > from) {
            work.push_back([&e, &s, a, from, n] {
                memcpy((uint8_t*) s.keys[a]->data + size_t(from) * KvCache::ROW_BYTES, e.cache.key(a, 0, 0) + size_t(from) * KvCache::ROW_BYTES,
                       size_t(n - from) * KvCache::ROW_BYTES);
            });
            work.push_back([&e, &s, a, from, n] {
                memcpy((uint8_t*) s.values[a]->data + size_t(from) * KvCache::ROW_BYTES,
                       e.cache.value(a, 0, 0) + size_t(from) * KvCache::ROW_BYTES, size_t(n - from) * KvCache::ROW_BYTES);
            });
        }
    }
    in_parallel(work);
    synced = n;
    user = &e;
    e.wrote_from = INT_MAX;
    seen = e.history;
    featn = 0;
    logits.clear(); // they belong to another token
    take_ms = now_ms() - t;
    return true;
}

bool PartialReader::own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) {
    constexpr int ROWS = Engine::MAX_ROWS;
    Session::Use use(session);
    if (!eng) return fail("no engine");
    if (user && user->wrote_from < (int) seen.size()) return fail("the engine has overwritten the text");
    if (!ready()) return false;
    if (to > part->state.rows) return fail("the text does not fit into the context");
    std::vector<float> all;
    for (int i = (int) seen.size(); i < to; i += ROWS) {
        const int n = std::min(ROWS, to - i);
        const bool capture = eng->capture;
        eng->capture = false;
        eng->forward(t.data() + i, n, 0, false, cpu_layers);
        eng->capture = capture;
        LayerGraph::Batch b;
        b.pos = i;
        b.n = b.logits = n;
        b.streams = eng->streams.p;
        if (const char* s = part->run(b, {nullptr, &all})) return fail(s);
        for (int k = 0; k < n; ++k) each(i + k, &all[size_t(k) * N_VOCAB]);
    }
    if (user) user->wrote_from = INT_MAX;
    seen.assign(t.begin(), t.begin() + to);
    return true;
}

} // namespace tridrake
