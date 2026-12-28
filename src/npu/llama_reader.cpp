#include "npu/llama_reader.h"
#include "base/options.h"
#include "llama-ext.h"
#include <algorithm>
#include <cstring>

namespace tridrake {
namespace {

template <class F> void parallel(int n, F&& f) {
    std::atomic<int> nx{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 12; ++k)
        th.emplace_back([&] {
            for (int i; (i = nx++) < n;) f(i);
        });
    for (auto& x : th) x.join();
}

// The backend turns weights into tiles one by one on one thread, at their first use (30 s). The experts are converted here first, on many
// threads, and marked as done.
constexpr uintptr_t TILED = 2;

void convert(ggml_tensor* t, std::vector<uint8_t>& raw) {
    const size_t n = ggml_nbytes(t), rb = ggml_row_size(t->type, t->ne[0]), tb = tile_bytes(t->type);
    const int in = (int) t->ne[0], rows = (int) t->ne[1], ex = (int) t->ne[2];
    if (raw.size() < n) raw.resize(n);
    parallel(64, [&](int i) {
        const size_t a = n / 64 * i, b = i == 63 ? n : n / 64 * (i + 1);
        memcpy(&raw[a], (uint8_t*) t->data + a, b - a);
    });
    parallel(ex, [&](int x) {
        uint8_t* o = (uint8_t*) t->data + size_t(x) * (rows / 32) * (in / 32) * tb;
        for (int r = 0; r < rows; r += 32)
            for (int k = 0; k < in / 32; ++k, o += tb) pack_tile(t->type, &raw[(size_t(x) * rows + r) * rb], rb, k, o);
    });
    t->extra = (void*) (uintptr_t(t->extra) | TILED);
}

} // namespace

bool LlamaReader::open(const char* path, int ctx, Model& M) {
    npu_settings();
    llama_log_set(Session::message, nullptr);
    llama_backend_init();
    static ggml_backend_dev_t dev[2] = {};
    dev[0] = npu_device().dev;
    if (!dev[0]) return fail("no HTP device");
    auto list = (int (*)(const llama_model*, ggml_tensor**, int))(void*) GetProcAddress(GetModuleHandleA("llama.dll"),
                                                                                        "tridrake_model_tensors");
    if (!list) return fail("this llama.dll lacks TriDrake's additions (third_party/patches)");
    auto mp = llama_model_default_params();
    mp.devices = dev;
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.use_extra_bufts = false;
    double t = now_ms();
    m = llama_model_load_from_file(path, mp);
    load_ms = now_ms() - t;
    if (!m) return fail("model did not load");

    t = now_ms();
    std::vector<ggml_tensor*> all(list(m, nullptr, 0));
    list(m, all.data(), (int) all.size());
    std::map<std::string, Model::TilesAt> at;
    std::vector<uint8_t> raw;
    const bool slow = getenv("TRIDRAKE_SLOWTILES"); // let the backend make the tiles, then compare them all with ours
    for (ggml_tensor* x : all)
        if (strstr(x->name, "_exps.weight") && !strstr(x->name, "blk.40.") && tile_bytes(x->type)) {
            experts[x->name] = x;
            at[x->name] = {x->data};
            if (!slow) convert(x, raw);
        }
    tiles_ms = now_ms() - t;
    if (slow) {
        bring_up(ctx);
        if (!ready()) return false;
        t = now_ms();
        const int bad = check_tiles(M);
        fprintf(stderr, "backend's tiles against ours: %d of all tiles differ (%.1f s)\n", bad, (now_ms() - t) / 1e3);
    }
    if (!M.share(at)) return fail("the experts in NPU memory are not laid out as expected");
    if (!slow) start_up([this, ctx] { bring_up(ctx); });
    engine_works(false);
    return true;
}

// one-off proof that the backend's own conversion and ours agree in every byte
int LlamaReader::check_tiles(Model& M) {
    std::atomic<int> bad{0};
    for (auto& [k, t] : experts) {
        const Mat m = M.mat(k, (int) t->ne[0]);
        const size_t tb = tile_bytes(m.type);
        const int in = (int) t->ne[0], rows = (int) t->ne[1];
        parallel(N_EXPERT, [&](int x) {
            const uint8_t* o = (uint8_t*) t->data + size_t(x) * (rows / 32) * (in / 32) * tb;
            uint8_t b[1024];
            std::vector<uint8_t> file(size_t(rows) * m.rb);
            bad += !M.read(m.p + x * file.size(), file.size(), file.data());
            for (int r = 0; r < rows; r += 32)
                for (int q = 0; q < in / 32; ++q, o += tb) {
                    pack_tile(m.type, &file[r * m.rb], m.rb, q, b);
                    bad += memcmp(b, o, tb) != 0;
                }
        });
    }
    return bad;
}

void LlamaReader::bring_up(int ctx) {
    const double t = now_ms();
    std::vector<llama_token> tk(48);
    for (int i = 0; i < 48; ++i) tk[i] = 1000 + 37 * i;
    {
        Session::Use use(session);
        batch = batch_for(ctx);
        c = llama_init_from_model(m, params(ctx, batch));
        if (!c) return failed_to_start("no context of this size");
        buffers = 0;
        for (const auto& [type, use_of] : llama_get_memory_breakdown(c))
            if (strncmp(ggml_backend_buft_name(type), "HTP", 3) == 0) buffers += use_of.context + use_of.compute;
        if (!fits(buffers, batch)) return failed_to_start("the context is too long for the NPU's address window");
        tap(true); // the largest working memory at once: replacing it later would need room for a second one
        if (llama_decode(c, llama_batch_get_one(tk.data(), 48))) return failed_to_start("the first batch failed");
        llama_synchronize(c);
    }
    map_ms = now_ms() - t;
    clear();
    if (const char* s = find_cache()) return failed_to_start(s);
    if (const char* s = session.start(npu_device().dev, atof(env("TRIDRAKE_PULSE", "2").c_str())))
        return failed_to_start(s);
    ready_at = now_ms();
    stage.store(READY, std::memory_order_release);
}

llama_context_params LlamaReader::params(int ctx, int batch) const {
    auto cp = llama_context_default_params();
    cp.n_ctx = ctx;
    cp.n_batch = cp.n_ubatch = batch;
    cp.n_outputs_max = 8;
    cp.n_threads = cp.n_threads_batch = 3;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0; // what KvCache expects
    return cp;
}

void LlamaReader::clear() {
    Session::Use use(session);
    llama_memory_clear(llama_get_memory(c), false); // only forgets: the rows may be in use by the engine
    seen.clear();
    featn = 0;
}

void LlamaReader::tap(bool on) {
    if (on == taps) return;
    for (int k = 0; k < FEATURES; ++k) llama_set_embeddings_layer_inp(c, feature_layer(k), on);
    taps = on;
}

bool LlamaReader::step(const std::vector<int>& all, int pos, int n, int features) {
    tap(features > 0);
    if (llama_decode(c, llama_batch_get_one(const_cast<int*>(all.data()) + pos, n))) return fail("decode failed");
    llama_synchronize(c);
    for (int k = 0; features && k < FEATURES; ++k) {
        const float* f = llama_get_embeddings_layer_inp(c, feature_layer(k));
        if (!f) return fail("no layer features");
        feat[k].insert(feat[k].end(), f + size_t(n - features) * N_EMBD, f + size_t(n) * N_EMBD);
    }
    return true;
}

bool LlamaReader::own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) {
    Session::Use use(session);
    tap(false);
    llama_batch b = llama_batch_init(8, 0, 1);
    if (user && user->wrote_from < (int) seen.size()) return fail("the engine has overwritten the text");
    bool ok = true;
    for (int i = (int) seen.size(); ok && i < to; i += 8) {
        b.n_tokens = std::min(8, to - i);
        for (int k = 0; k < b.n_tokens; ++k) {
            b.token[k] = t[i + k];
            b.pos[k] = i + k;
            b.n_seq_id[k] = 1;
            b.seq_id[k][0] = 0;
            b.logits[k] = 1;
        }
        ok = !llama_decode(c, b);
        if (ok)
            for (int k = 0; k < b.n_tokens; ++k) each(i + k, llama_get_logits_ith(c, k));
    }
    llama_batch_free(b);
    if (user) user->wrote_from = INT_MAX;
    seen.assign(t.begin(), t.begin() + to);
    return ok ? true : fail("decode failed");
}

// never leave while the driver is still mapping: ending the process then can jam the NPU for minutes
void LlamaReader::close() {
    wait();
    stage = STARTING;
    session.stop();
    if (c) llama_free(c);
    if (m) llama_model_free(m);
    c = nullptr;
    m = nullptr;
}

} // namespace tridrake
