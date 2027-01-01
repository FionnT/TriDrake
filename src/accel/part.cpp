#include "accel/part.h"
#include "accel/reader.h"
#include "accel/room.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace tridrake {

const char* Part::open(const Model& M, int rows, int most, Session& lock) {
    session = &lock;
    model = &M;
    device = find();
    if (!device.dev) return missing();
    int graph_from = from; // the first layer whose weights this part holds
    if (owner) {
        if (const char* s = weights.borrow(M, device, owner->weights, from, to)) return s;
        if (const char* s = state.borrow(device, owner->state, fresh_rows(rows), to)) return s;
    } else {
        const int holds_from = weights_from >= 0 ? weights_from : (cpu_prefix ? cpu_prefix : first);
        if (const char* s = weights.load(M, device, holds_from, to, to == N_LAYER, tiles_lent = from)) return s;
        if (const char* s = state.allocate(device, rows, fresh_rows(rows), first, to,
                                           first < from ? std::max(from, lends) : from, most))
            return s;
        graph_from = holds_from;
    }
    backend = ggml_backend_dev_init(device.dev, nullptr);
    if (!backend) return "no backend";
    graph = make_graph();
    graph->from = graph_from;
    graph->to = to;
    return nullptr;
}

void Part::let_go(int layers) {
    Session::Use use(*session);
    if (!layers) graph.reset(); // else it stays, because giving the NPU its working memory again takes half a second
    state.release();
    weights.give_back(from + layers);
    to = from + std::min(layers, to - from);
}

const char* Part::hold(int layers) {
    if (!layers) return nullptr;
    if (hold_fails) return "it does not take the longer cache, for a test";
    Session::Use use(*session);
    if (from + layers > to)
        if (const char* s = weights.borrow(*model, device, owner->weights, to, from + layers)) return s;
    to = from + layers;
    if (const char* s = state.borrow(device, owner->state, fresh_rows(owner->state.rows), to)) return s;
    if (!graph) graph = make_graph();
    graph->from = from;
    graph->to = to;
    return take_working_memory();
}

const char* Part::own(int layer) {
    Session::Use use(*session);
    to = layer + 1;
    return weights.load(*model, device, layer, layer + 1, false);
}

void Part::give_up(int layer) {
    Session::Use use(*session);
    weights.give_back(layer);
    to = layer;
}

void Part::drop(int layer) {
    Session::Use use(*session);
    weights.give_back(layer, layer + 1);
}

const char* Part::fetch(int layer) {
    if (fetch_fails) return "no memory for a layer, for a test";
    Session::Use use(*session);
    return weights.load(*model, device, layer, layer + 1, false, tiles_lent);
}

const char* Part::resize(int rows, int first_layer) {
    Session::Use use(*session);
    const char* const s = state.resize(device, rows);
    moved();
    from = graph->from = first_layer;
    const char* const t = take_working_memory();
    return s ? s : t;
}

const char* Part::take_working_memory() {
    size_t size = 0;
    if (const char* s = graph->measure(size)) return s;
    return graph->reserve();
}

const char* Part::bring_up(bool lent) {
    if (const char* s = take_working_memory()) return s;
    constexpr int N = 48;
    std::vector<float> x(size_t(N) * N_STREAM * N_EMBD);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * std::sin(0.7f * i); // anything but zeros
    LayerGraph::Batch b;
    b.n = N;
    b.from = graph->from; // the layers whose weights this part holds
    b.to = to;
    if (lent && !state.outside())
        b.pos = state.rows - N; // outside: the first batch leaves the cache alone (NpuGraph::trial)
    (from ? b.streams : b.embedding) = x.data();
    b.ngram = x.data();
    b.logits = to == N_LAYER;
    std::vector<float> logits;
    state.clear();
    graph->trial = true;
    if (run(b, {nullptr, &logits})) return "the first batch failed"; // not run_range(): a split part overrides run()
    graph->trial = false;
    if (!buffers) buffers = state.bytes + graph->working_bytes();
    state.clear();
    return after_first_batch();
}

const char* Part::run(LayerGraph::Batch b, const Results& r) {
    // graph->from, not from: a part whose first layers are shifted in through slots (accel/stream_reader.h) holds the weights from
    // further up, and running the shifted-in ones here would read weights it does not have
    b.from = graph ? graph->from : from;
    b.to = to;
    return run_range(b, r);
}

const char* Part::run_range(LayerGraph::Batch b, const Results& r) {
    Session::Use use(*session);
    const LayerGraph::Batch whole = b;
    b.from = whole.from;
    b.to = whole.to;
    double run_ms = 0, pick_ms = 0, build_ms = 0;
    int graphs = 0;
    for (int at = 0; at < whole.n; at += b.n) {
        b.pos = whole.pos + at;
        b.n = std::min(most(), whole.n - at);
        const bool last = at + b.n == whole.n;
        if (whole.embedding) b.embedding = whole.embedding + size_t(at) * N_EMBD;
        if (whole.ngram) b.ngram = whole.ngram + size_t(at) * N_EMBD;
        if (whole.streams) b.streams = whole.streams + size_t(at) * N_STREAM * N_EMBD;
        if (whole.out) b.out = whole.out + size_t(at) * N_STREAM * N_EMBD;
        b.logits = last ? whole.logits : 0;
        const int first = std::max(0, whole.n - r.wanted - at), wanted = std::max(0, b.n - first);
        b.features = wanted > 0;
        if (const char* s = graph->run(b)) return s;
        run_ms += graph->run_ms;
        pick_ms += graph->pick_ms;
        build_ms += graph->build_ms;
        graphs += graph->graphs;
        for (int k = 0; wanted && k < Reader::FEATURES; ++k) {
            if (Reader::feature_layer(k) < whole.from || Reader::feature_layer(k) >= whole.to) continue;
            std::vector<float>& kept = r.features[k];
            const size_t had = kept.size();
            kept.resize(had + size_t(wanted) * N_EMBD);
            graph->features(k, first, wanted, &kept[had]);
        }
    }
    spent_ms += run_ms;
    if (whole.logits && whole.to == N_LAYER) {
        r.logits->resize(size_t(whole.logits) * N_VOCAB);
        graph->logits(r.logits->data());
    }
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(stderr,
                "  at %d: %s %.0f ms in %d graphs, CPU for them %.0f ms, building %.0f ms; %.0f MiB, grown %d times\n",
                whole.pos, name, run_ms, graphs, pick_ms, build_ms, graph->working_bytes() / 1048576., graph->grown);
    return nullptr;
}

const char* Part::trouble() {
    if (graphics_room_is_gone(device.silent ? 0.5 : 0.1)) {
        session->doubtful = true;
        return "other programs use too much graphics memory";
    }
    if ((session->doubtful || graphics_room_is_unknown()) && device.silent && !session->right())
        return "it computes nonsense since graphics memory ran out. Please restart TriDrake";
    session->doubtful = false;
    return nullptr;
}

void Part::close() {
    if (!before_close()) {
        (void) graph.release();
        backend = nullptr;
        state.abandon();
        weights.abandon();
        return;
    }
    graph.reset();
    state.release();
    if (backend) ggml_backend_free(backend);
    backend = nullptr;
    weights.release();
}

} // namespace tridrake
