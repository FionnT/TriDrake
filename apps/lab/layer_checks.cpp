// Single layers of our own graph, on the NPU or the GPU, against the CPU engine. The engine's inner values are stored once in a file, so that a run on the device
// needs only the weights of the layers it checks (0.6 GB each) and no engine.
#include "common.h"
#include "npu/graph.h"
#include "accel/session.h"
#include "gpu/device.h"
#include "gpu/part.h"
#include "npu/device.h"
#include <filesystem>
#include <map>

namespace tridrake::lab {

namespace {

using Values = std::map<std::string, std::vector<float>>;

std::string at(const char* name, int l) {
    return std::string(name) + "-" + std::to_string(l);
}

void store(const std::string& path, const Values& v) {
    std::ofstream f(path, std::ios::binary);
    for (const auto& [name, x] : v) {
        char head[72] = {};
        name.copy(head, 63);
        const uint64_t n = x.size();
        memcpy(head + 64, &n, 8);
        f.write(head, sizeof head);
        f.write((const char*) x.data(), std::streamsize(n * sizeof(float)));
    }
}

Values fetch(const std::string& path) {
    Values v;
    std::ifstream f(path, std::ios::binary);
    char head[72];
    while (f.read(head, sizeof head)) {
        uint64_t n;
        memcpy(&n, head + 64, 8);
        auto& x = v[head];
        x.resize(n);
        f.read((char*) x.data(), std::streamsize(n * sizeof(float)));
    }
    return v;
}

// every model has a folder with references of its own
std::string file_for(const std::string& ref, const std::string& text) {
    return "out/layers/" + std::filesystem::path(ref).filename().string() + "-" + text + ".bin";
}

// How much of y there is in x: below 1 if x is too small everywhere, which costs more than the same error without a direction
double gain(const std::vector<float>& x, const std::vector<float>& y) {
    double both = 0, own = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        both += double(x[i]) * y[i];
        own += double(y[i]) * y[i];
    }
    return both / own;
}

// the last tokens of a convolution's input, oldest first
std::vector<float> ring_rows(const float* ring, int n, int tokens) {
    std::vector<float> x;
    for (int k = n - tokens; k < n; ++k) {
        const float* p = ring + size_t(k & (Engine::RING - 1)) * DeviceState::CONV;
        x.insert(x.end(), p, p + DeviceState::CONV);
    }
    return x;
}

// the same from [channel][token]
std::vector<float> history_rows(const ggml_tensor* t) {
    const auto* d = (const float*) t->data;
    const int tokens = (int) t->ne[0];
    std::vector<float> x(ggml_nelements(t));
    for (int c = 0; c < DeviceState::CONV; ++c)
        for (int k = 0; k < tokens; ++k) x[size_t(k) * DeviceState::CONV + c] = d[size_t(c) * tokens + k];
    return x;
}

std::vector<float> floats(const uint8_t* rows8, int rows, int width) {
    std::vector<float> x(size_t(rows) * width);
    for (int p = 0; p < rows; ++p)
        row8_to_float(rows8 + size_t(p) * (width / 32 * Q80_BYTES), &x[size_t(p) * width], width);
    return x;
}

std::vector<float> floats(const f16* p, size_t n) {
    std::vector<float> x(n);
    ggml_fp16_to_fp32_row((const ggml_fp16_t*) p, x.data(), (int64_t) n);
    return x;
}

} // namespace

// CPU: read a text and keep what goes into and comes out of the first layers
int layer_reference(Bench b, const std::string& name, int layers) {
    Engine& e = b.e;
    const auto t = load<int>(b.ref + "/" + name + ".ids");
    const int n = (int) t.size();
    Values v;
    e.reset();
    e.tap = [&](const char* what, int l, const float* x, int per) {
        static const char* const KEEP[] = {"ple_embd",    "after_ple", "linear_attn_out",
                                           "attn_output", "ffn_out",   "l_last"};
        if (l >= layers ||
            std::none_of(std::begin(KEEP), std::end(KEEP), [&](const char* k) { return !strcmp(k, what); }))
            return;
        if (per < 0) { // one row of the n-gram table
            v["ple_embd"].insert(v["ple_embd"].end(), x, x + N_EMBD);
            return;
        }
        if (l < 0) return;
        auto& to = v[at(what, l)];
        to.insert(to.end(), x, x + size_t(per) * e.R);
    };
    read_cpu(e, nullptr, t);
    e.tap = nullptr;
    const auto s = e.save();
    for (int l = 0; l < layers; ++l) {
        const int a = l / 4;
        if (is_sparse(l)) {
            v[at("keys", l)] = floats(e.cache.key(a, 0, 0), n, N_KV_HEAD * HEAD_DIM);
            v[at("values", l)] = floats(e.cache.value(a, 0, 0), n, N_KV_HEAD * HEAD_DIM);
            v[at("index", l)] =
                floats(e.index_pool + size_t(a) * (e.index_pool.n / N_SPARSE), size_t(n / BLOCK) * Engine::DIM);
        } else {
            const size_t size = size_t(Engine::STATE_HEADS) * Engine::DIM * Engine::DIM;
            const float* d = &s.delta_state[(l - a) * size];
            v[at("delta", l)].assign(d, d + size);
            v[at("conv", l)] = ring_rows(&s.conv_ring[size_t(l) * Engine::RING * DeviceState::CONV], n, 3);
        }
    }
    v["ngram"] = ring_rows(s.ngram_ring.data(), n, 9);
    std::filesystem::create_directories("out/layers");
    store(file_for(b.ref, name), v);
    printf("%s: %d tokens, %zu sets of values kept\n", name.c_str(), n, v.size());
    return 0;
}

// NPU or GPU: the same layers from our own graph, first each one with exact inputs, then all in a row
int layers_on(bool gpu, const Model& M, const std::string& ref, const std::string& name, int layers, int batch,
              int from) {
    if (!gpu) npu_settings();
    ggml_log_set(Session::message, nullptr);
    const char* problem = "no NPU";
    const Device dev = gpu ? gpu_device(problem) : npu_device();
    if (!dev.dev) {
        puts(problem);
        return 1;
    }
    if (batch < 1) batch = gpu ? GpuPart::MAX_TOKENS : NpuGraph::MAX_TOKENS;
    const auto ids = load<int>(ref + "/" + name + ".ids");
    const int n = (int) ids.size();
    const Values v = fetch(file_for(ref, name));
    if (v.empty()) {
        puts("no reference: run layerref first");
        return 1;
    }
    auto want = [&](const std::string& k) -> const std::vector<float>& {
        return v.at(k);
    };
    std::vector<float> embedding(size_t(n) * N_EMBD);
    for (int i = 0; i < n; ++i) M.embd_f(M.embd.p + size_t(ids[i]) * M.embd.rb, &embedding[size_t(i) * N_EMBD], N_EMBD);

    double t = now_ms();
    DeviceWeights w;
    if (const char* s = w.load(M, dev, from, layers, false)) {
        puts(s);
        return 1;
    }
    DeviceState st;
    if (const char* s =
            st.allocate(dev, round_context(n), !gpu && env_int("TRIDRAKE_OUTSIDE", 0) ? NpuGraph::MAX_TOKENS : 0)) {
        puts(s);
        return 1;
    }
    printf(
        "layers %d to %d: %.2f GiB of weights, %.0f MiB of cache and state, %.0f outside the NPU's window, loaded in "
        "%.1f s\n",
        from, layers - 1, w.bytes / 1073741824., st.bytes / 1048576., st.bytes_outside / 1048576.,
        (now_ms() - t) / 1e3);

    Session session;
    ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
    if (!backend) {
        puts("no backend");
        return 1;
    }
    int bad = 0;
    {
        std::unique_ptr<LayerGraph> made;
        NpuGraph* npu = nullptr;
        if (gpu)
            made = std::make_unique<LayerGraph>(backend, w, st, batch);
        else {
            made = std::make_unique<NpuGraph>(backend, w, st);
            npu = (NpuGraph*) made.get();
            npu->gather_from = env_int("TRIDRAKE_GATHER", npu->gather_from);
        }
        LayerGraph& graph = *made;
        double pick_ms = 0, blocks = 0;
        int graphs = 0;
        auto read = [&](int a, int z, bool exact, bool taps, double* ms, Values* out) {
            for (int p = 0; p < n; p += batch) {
                LayerGraph::Batch b;
                b.from = a;
                b.to = z;
                b.pos = p;
                b.n = std::min(batch, n - p);
                b.taps = taps;
                b.ngram = &want("ple_embd")[size_t(p) * N_EMBD];
                if (exact && a)
                    b.streams = &want(at("l_last", a - 1))[size_t(p) * N_STREAM * N_EMBD];
                else
                    b.embedding = &embedding[size_t(p) * N_EMBD];
                Session::Use use(session);
                if (const char* s = graph.run(b)) {
                    printf("layers %d to %d, tokens from %d: %s\n", a, z - 1, p, s);
                    return false;
                }
                graphs = graph.graphs;
                blocks = npu ? npu->blocks_per_group : 0;
                pick_ms = graph.pick_ms;
                if (ms) {
                    ms[0] += graph.build_ms;
                    ms[1] += graph.run_ms;
                }
                if (out)
                    graph.tap([&](const char* what, int l, const std::vector<float>& x, int) {
                        auto& to = (*out)[at(what, l)];
                        to.insert(to.end(), x.begin(), x.end());
                    });
            }
            return true;
        };
        auto states = [&](int l) {
            const int a = l / 4;
            auto err = [&](const char* what, const std::vector<float>& x) {
                const auto& y = want(at(what, l));
                printf(" %s %.3f", what, relative_error(x.data(), y.data(), y.size()));
            };
            if (is_sparse(l)) {
                err("keys", floats((const uint8_t*) st.keys[a]->data, n, N_KV_HEAD * HEAD_DIM));
                err("values", floats((const uint8_t*) st.values[a]->data, n, N_KV_HEAD * HEAD_DIM));
                err("index", floats((const f16*) st.index[a]->data, size_t(n / BLOCK) * Engine::DIM));
            } else {
                const auto* d = (const float*) st.delta[l]->data;
                err("delta", {d, d + ggml_nelements(st.delta[l])});
                err("conv", history_rows(st.conv[l]));
                if (l == 1) {
                    const auto x = history_rows(st.ngram);
                    printf(" n-gram %.3f", relative_error(x.data(), want("ngram").data(), x.size()));
                }
            }
        };

        puts("each layer with exact inputs, error of its parts and of the state it leaves:");
        for (int l = from; l < layers && !bad; ++l) {
            Values out;
            st.clear();
            if (!read(l, l + 1, true, true, nullptr, &out)) {
                bad = 1;
                break;
            }
            printf("  layer %d:", l);
            for (const char* k : {"after_ple", "linear_attn_out", "attn_output", "ffn_out", "l_last"}) {
                const auto it = out.find(at(k, l));
                if (it == out.end()) continue;
                const auto& y = want(at(k, l));
                const double r = relative_error(it->second.data(), y.data(), y.size());
                printf(" %s %.4f", k, r);
                if (strcmp(k, "l_last")) printf(" (x %.3f)", gain(it->second, y));
                if (!(r < 0.2)) bad = 1;
            }
            printf(" | state:");
            states(l);
            double ms[2] = {};
            for (int k = 0; k < 4 && !bad; ++k) {
                if (k == 1) ms[0] = ms[1] = 0;
                st.clear();
                if (!read(l, l + 1, true, false, ms, nullptr)) bad = 1;
            }
            printf(" | %.1f ms, %d operators\n", ms[1] / 3, graph.nodes);
        }
        if (!bad && !from) {
            double ms[2] = {};
            st.clear();
            Values out;
            if (!read(0, layers, true, true, nullptr, &out)) bad = 1;
            puts("all layers in a row:");
            for (int l = 0; l < layers && !bad; ++l) {
                const auto &x = out.at(at("l_last", l)), &y = want(at("l_last", l));
                printf("  layer %d: l_last %.4f | state:", l, relative_error(x.data(), y.data(), y.size()));
                states(l);
                printf("\n");
            }
            for (int k = 0; k < 4 && !bad; ++k) {
                if (k == 1) ms[0] = ms[1] = 0; // the first run plans its memory
                st.clear();
                if (!read(0, layers, true, false, ms, nullptr)) bad = 1;
            }
            printf(
                "without taps: %.1f ms per layer for %d tokens in batches of %d; building the graph %.1f ms in all; %d "
                "operators; %.0f MiB of working memory\n",
                ms[1] / 3 / layers, n, batch, ms[0] / 3, graph.nodes, graph.working_bytes() / 1048576.);
            if (graphs > 1)
                printf(
                    "last batch in %d graphs: %.1f ms on the CPU for picks, masks and inputs, %.0f blocks per group\n",
                    graphs, pick_ms, blocks);
        }
    }
    ggml_backend_free(backend);
    return bad;
}

} // namespace tridrake::lab
