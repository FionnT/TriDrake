#include "accel/stream_reader.h"
#include "base/options.h"
#include "base/leave.h"
#include "base/parallel.h"
#include "npu/part.h"
#include <algorithm>
#include <cstring>
#include <future>
#include <thread>

namespace tridrake {

// ms per token and layer: the CPU as measured with this model (139 tokens per second for all 40 layers), the NPU as in room.cpp
constexpr double CPU_LAYER_MS = 0.18, NPU_LAYER_MS = 0.0295;
// ms per token for one layer that is shifted into its slot: 44 ms for a batch of 512 (DeviceWeights::refill, lab job "refill")
constexpr double REFILL_MS = 0.086;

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

StreamReader::StreamReader(int cpu_layers, bool gpu_attention, bool gpu_attn_q4)
    : Reader("NPU and CPU"), cpu_layers(std::clamp(cpu_layers, 2, N_LAYER - 1)), gpu_attention(gpu_attention),
      gpu_attn_q4(gpu_attn_q4) {}

Reader::Cost StreamReader::cost() const {
    // the CPU reads its two layers and the NPU the others at the same time, and the NPU pays a copy for every layer it shifts in
    return {400, std::max(stream_from * CPU_LAYER_MS,
                          (N_LAYER - stream_from) * NPU_LAYER_MS + (resident_from - stream_from) * REFILL_MS)};
}

bool StreamReader::open(const char*, int ctx, Model& M) {
    ggml_log_set(Session::message, nullptr);
    model = &M;
    const double t = now_ms();
    const int most = round_context(ctx);
    // The layers the CPU would read whole are shifted into the NPU one at a time instead: it keeps only the first two, the n-gram layer and
    // the one before it, and the NPU reads the rest of them out of slots. Each slot costs as much as a layer, so the NPU holds as many layers
    // as it would otherwise, fewer by the number of slots.
    stream_from = 2;
    resident_from = cpu_layers + SLOTS;
    if (resident_from > N_LAYER - 4) // so little would stay resident that the slots cost more than they are worth
        return fail("too few layers of this model fit in the NPU for --stream to pay");
    fprintf(stderr, "  the CPU reads the first %d layers; the NPU holds %d and shifts the %d between them in through slots\n",
            stream_from,
            N_LAYER - resident_from, resident_from - stream_from);
    // With an image of each shifted-in layer the CPU needs no tiles of its own for them: it writes with the images, and a refill is a copy.
    // That is what makes the images affordable: 13 of them cost the same RAM as the 13 layers of tiles they replace.
    images_here = true;
    part = std::make_unique<NpuPart>(N_LAYER, nullptr, stream_from, gpu_attention, gpu_attn_q4);
    npu = static_cast<NpuPart*>(part.get());
    part->weights_from = resident_from;
    if (const char* s = part->open(M, most, most, session)) {
        part->close();
        part.reset();
        return fail(s);
    }
    load_ms = now_ms() - t;
    // The slots are mapped now, while nothing else uses the NPU: 0.15 s for each.
    if (const char* s = npu->make_slots(M, stream_from, resident_from, SLOTS)) {
        part->close();
        part.reset();
        return fail(s);
    }
    // The experts of the model are q4_0, which the CPU cannot read a row at a time: it needs tiles of every layer it reads, and those the NPU
    // holds it reads in place. That is all the layers below resident_from, not just the two the CPU reads.
    if (!M.share(part->weights.experts(), resident_from, N_LAYER))
        return fail("the experts in the NPU's memory are not laid out as expected");
    batch = std::min(BATCH, part->most());
    start_up([this] { bring_up(); });
    engine_works(false);
    return true;
}

void StreamReader::bring_up() {
    const double t = now_ms();
    if (const char* s = part->bring_up(false)) return failed_to_start(s);
    buffers += part->buffers;
    map_ms = now_ms() - t;
    clear();
    ready_at = now_ms();
    stage.store(READY, std::memory_order_release);
}

void StreamReader::close() {
    wait();
    stage = STARTING;
    session.stop();
    if (part) part->close();
}

void StreamReader::clear() {
    Session::Use use(session);
    if (part) part->state.clear();
    seen.clear();
    featn = 0;
    synced = 0;
}

// The layers of these n tokens that the NPU reads, from the streams that the CPU's layers left: the shifted-in ones one at a time out of
// their slots, then the ones the NPU holds. Returns an error text, or nullptr.
const char* StreamReader::npu_read(const float* streams, int pos, int n, int logits, std::vector<float>* out,
                                    std::vector<float>* features, int wanted) {
    const float* x = streams;
    // The next streamed layer's weights are copied into their own slot while this one is computed: the copy is a memcpy that touches no
    // library, and the slot it fills is not the one the graph reads. One copy in flight: two and three were measured and are not faster, the
    // copies and the NPU's own reading of its weights being bound by the same bandwidth.
    std::future<const char*> ahead;
    auto copied = [&]() -> const char* { return ahead.valid() ? ahead.get() : nullptr; };
    for (int l = stream_from; l < resident_from; ++l) {
        if (const char* s = copied()) return s;
        if (const char* s = npu->stream(l)) return s;
        if (l + 1 < resident_from && npu->has_image(l + 1) && npu->slot_of(l + 1) != npu->slot_of(l))
            ahead = std::async(std::launch::async, [p = npu, next = l + 1] { return p->stream_copy(next); });
        float* const to = scratch[(l - stream_from) & 1].data();
        LayerGraph::Batch b;
        b.from = l;
        b.to = l + 1;
        b.pos = pos;
        b.n = n;
        b.streams = x;
        b.out = to;
        b.weights = npu->slot_of(l);
        if (const char* s = part->run_range(b, {nullptr, nullptr, 0})) return s;
        if (const char* s = npu->keep_image(l)) return s; // the weights as the library left them, for the next batch
        x = to;
        if (getenv("TRIDRAKE_TRACE")) {
            double sum = 0;
            for (size_t i = 0, c = size_t(n) * N_STREAM * N_EMBD; i < c; ++i) sum += x[i];
            fprintf(stderr, "  layer %d out of slot %d: %.6f\n", l, b.weights, sum);
        }
    }
    if (const char* s = copied()) return s;
    if (images_here && !images_shared && npu->images_of(stream_from, resident_from)) share_images();
    LayerGraph::Batch b;
    b.from = resident_from;
    b.to = N_LAYER;
    b.pos = pos;
    b.n = n;
    b.streams = x;
    b.logits = logits;
    return part->run_range(b, {features, out, wanted});
}

// The CPU's own layers of one batch, from `pos` on. Its state moves on with every pass, which is why a batch that is computed ahead of the
// NPU can be taken back (undo_ahead) if the read does not go on there.
void StreamReader::cpu_pass(const std::vector<int>& all, int pos, int n, float* to) {
    Engine& e = *eng;
    for (int at = 0; at < n; at += Engine::MAX_ROWS) {
        const int k = std::min(Engine::MAX_ROWS, n - at);
        e.forward(all.data() + pos + at, k, 0, false, stream_from);
        memcpy(to + size_t(at) * N_STREAM * N_EMBD, e.streams.p, size_t(k) * N_STREAM * N_EMBD * sizeof(float));
    }
}

void StreamReader::undo_ahead() {
    if (!ahead.pending()) return;
    if (ahead.thread.joinable()) ahead.thread.join();
    if (eng) eng->load(ahead.snap);
    if (getenv("TRIDRAKE_TRACE")) fprintf(stderr, "  gave back the CPU's pass for the batch at %d\n", ahead.pos);
    ahead.pos = -1;
    ahead.snap = {};
}

void StreamReader::read_finished() {
    undo_ahead();
    if (capture_saved >= 0 && eng) eng->capture = capture_saved != 0;
    capture_saved = -1;
    batches = 0;
}

// A read that was stopped has moved the engine through the CPU's layers, and nobody will call give() for it: the engine gets the NPU's layers
// here, so that its state is whole and the next question starts from the text that was read.
bool StreamReader::drain() {
    if (stopped && eng && !seen.empty()) hand_over(*eng);
    return true;
}

void StreamReader::share_images() {
    std::map<std::string, Model::TilesAt> at;
    for (int l = stream_from; l < resident_from; ++l) {
        const std::vector<uint8_t>* image = npu->image_of(l);
        if (!image) return;
        for (const auto& [name, tiles] : part->weights.experts_in(npu->slot_of(l), l, *image)) at[name] = tiles;
    }
    if (!model->share(at, stream_from, resident_from, false)) return;
    images_shared = true;
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(stderr, "  the CPU writes with the images of layers %d to %d\n", stream_from, resident_from - 1);
}

// n tokens of the text from pos on: the CPU takes them through its two layers, the NPU through the other 38. Every shifted-in layer costs a copy
// and a graph, both paid per batch and not per token, so the CPU's layers of the batch that follows this one are computed meanwhile, on a thread
// of their own: they depend only on the CPU's own state.
bool StreamReader::step(const std::vector<int>& all, int pos, int n, int features) {
    if (const char* s = part->trouble()) return fail(s);
    if (!eng) return fail("no engine");
    leave_if_asked("reading");
    Engine& e = *eng;
    const int left = (int) all.size() - pos - n;
    const size_t stride = size_t(batch) * N_STREAM * N_EMBD; // a whole batch, for either half of `flow`
    flow.resize(std::max(flow.size(), 2 * stride));
    float* const mine = flow.data() + size_t(batches & 1) * stride;
    if (capture_saved < 0) capture_saved = e.capture ? 1 : 0;
    e.capture = false; // the NPU keeps the features of the last tokens: its layers are the ones the drafter reads them from
    if (ahead.pending() && ahead.pos == pos && ahead.n == n) { // what the batch before this one left running
        ahead.thread.join();
        ahead.pos = -1;
    } else {
        undo_ahead(); // a batch that was computed but is not this one
        cpu_pass(all, pos, n, mine);
    }
    for (std::vector<float>& s : scratch) s.resize(std::max(s.size(), size_t(n) * N_STREAM * N_EMBD));
    // and the next batch's, while the NPU takes this one
    const int next = pos + n, more = (int) all.size() - next;
    if (more > 0) {
        const int k = std::min(batch, more);
        ahead.pos = next;
        ahead.n = k;
        ahead.slot = (batches + 1) & 1;
        ahead.snap = e.save();
        float* const to = flow.data() + size_t(ahead.slot) * stride; // after the resize above: k never exceeds batch
        ahead.thread = std::thread([this, &all, next, k, to] { cpu_pass(all, next, k, to); });
    }
    const char* s = npu_read(mine, pos, n, left ? 0 : 1, &logits, feat, features);
    ++batches;
    return s ? fail(s) : true;
}

// the state of the part's layers, into the engine. The engine has the state of its own layers already: it read them.
void StreamReader::hand_over(Engine& e) {
    const int n = (int) seen.size();
    DeviceState& s = part->state;
    e.team.idle();
    std::vector<std::function<void()>> work;
    bytes = 0;
    for (int l = stream_from; l < N_LAYER; ++l) {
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
        // the rows before `synced` are the same in both: they were copied over once. With --gpu-attn the engine's cache is
        // this very memory (lend_cache), so there is nothing to copy at all.
        if (!e.cache.uses((const uint8_t*) s.keys[a]->data) && n > synced) {
            const int from = synced;
            const size_t row = e.cache.row_bytes();
            bytes += 2 * size_t(n - from) * row;
            work.push_back([&e, &s, a, from, n, row] {
                memcpy(e.cache.key(a, 0, 0) + size_t(from) * row, (const uint8_t*) s.keys[a]->data + size_t(from) * row,
                       size_t(n - from) * row);
            });
            work.push_back([&e, &s, a, from, n, row] {
                memcpy(e.cache.value(a, 0, 0) + size_t(from) * row,
                       (const uint8_t*) s.values[a]->data + size_t(from) * row, size_t(n - from) * row);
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
bool StreamReader::give(Engine& e, Drafter* d) {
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

void StreamReader::lend_cache(Engine& e) {
    if (!part) return;
    uint8_t *k[N_SPARSE], *v[N_SPARSE];
    for (int a = 0; a < N_SPARSE; ++a) {
        k[a] = (uint8_t*) part->state.keys[a]->data;
        v[a] = (uint8_t*) part->state.values[a]->data;
    }
    e.cache.attach(k, v, part->state.rows, part->state.keys[0]->type == GGML_TYPE_Q4_0);
    e.wrote_from = INT_MAX;
    user = &e;
}

bool StreamReader::take(Engine& e) {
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
    const int from = 0; // all rows: since the last hand-over the engine may have come from another conversation, or have replaced some
    std::vector<std::function<void()>> work;
    for (int l = stream_from; l < N_LAYER; ++l) {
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
        if (!e.cache.uses((const uint8_t*) s.keys[a]->data) && n > from) {
            const size_t row = e.cache.row_bytes();
            work.push_back([&e, &s, a, from, n, row] {
                memcpy((uint8_t*) s.keys[a]->data + size_t(from) * row, e.cache.key(a, 0, 0) + size_t(from) * row,
                       size_t(n - from) * row);
            });
            work.push_back([&e, &s, a, from, n, row] {
                memcpy((uint8_t*) s.values[a]->data + size_t(from) * row, e.cache.value(a, 0, 0) + size_t(from) * row,
                       size_t(n - from) * row);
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

bool StreamReader::own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) {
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
        eng->forward(t.data() + i, n, 0, false, stream_from);
        eng->capture = capture;
        for (std::vector<float>& s : scratch) s.resize(std::max(s.size(), size_t(n) * N_STREAM * N_EMBD));
        if (const char* s = npu_read(eng->streams.p, i, n, n, &all, nullptr, 0)) return fail(s);
        for (int k = 0; k < n; ++k) each(i + k, &all[size_t(k) * N_VOCAB]);
    }
    if (user) user->wrote_from = INT_MAX;
    seen.assign(t.begin(), t.begin() + to);
    return true;
}

} // namespace tridrake
