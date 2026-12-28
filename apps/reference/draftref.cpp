// draftref - reference drafts from llama.cpp's own DFlash2 on the CPU (needs the ple-flash llama.dll, which exports the hc_mixed features the drafter was trained on).
// Follows stock llama.cpp's greedy continuation (ref/<name>.greedy) token by token. At every token it asks for 7 guesses and saves the guesses and their probabilities.
// DRAFT_DEV=cpu|gpu|npu times the draft with its weights on that device instead (the target stays on the CPU) and saves nothing; NPUHOST_BACKENDS lists backend DLLs to load (none needed with GenieX's ggml, which links them).
// usage: draftref <model.gguf> <draft.gguf> <ref folder> <names separated by ;> <steps>
#define NOMINMAX
#include <windows.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

template <class T> static std::vector<T> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        printf("cannot open %s\n", p.c_str());
        exit(4);
    }
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), v.size() * sizeof(T));
    return v;
}

template <class T> static void save(const std::string& p, const std::vector<T>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    fwrite(v.data(), sizeof(T), v.size(), f);
    fclose(f);
}

static bool split = false;
static double t_body = 0;
static LARGE_INTEGER qpf;

static double now_ms() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart * 1e3 / qpf.QuadPart;
}

static bool on_node(ggml_tensor* t, bool ask, void*) {
    if (!split) return false;
    const bool me = !strcmp(t->name, "result_norm");
    if (!ask && me) t_body = now_ms();
    return ask ? me : true;
} // stops the graph once, after the last layer, to separate layers from output head

static ggml_backend_dev_t find_dev(const char* reg) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (!strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), reg)) return d;
    }
    return nullptr;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    QueryPerformanceFrequency(&qpf);
    const char* dev = getenv("DRAFT_DEV");
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 6) return 1;
    const std::string ref = argv[3];
    const int steps = atoi(argv[5]), K = 7;
    llama_log_set(
        [](ggml_log_level l, const char* s, void*) {
            if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
        },
        nullptr);
    if (const char* list = getenv("NPUHOST_BACKENDS")) {
        std::stringstream bs(list);
        std::string b;
        while (std::getline(bs, b, ';'))
            if (!ggml_backend_load(b.c_str())) {
                printf("cannot load %s\n", b.c_str());
                return 2;
            }
    }
    llama_backend_init();
    char dll[MAX_PATH] = {};
    GetModuleFileNameA(GetModuleHandleA("llama.dll"), dll, MAX_PATH);
    printf("llama.dll %s\n", dll);
    ggml_backend_dev_t none[1] = {nullptr};
    auto mp = llama_model_default_params();
    mp.use_extra_bufts = false;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model *m = llama_model_load_from_file(argv[1], mp), *dm;
    {
        auto q = mp;
        ggml_backend_dev_t on[2] = {};
        if (dev && strcmp(dev, "cpu")) {
            on[0] = find_dev(!strcmp(dev, "gpu") ? "OpenCL" : "HTP");
            if (!on[0]) {
                printf("no %s device\n", dev);
                return 3;
            }
            q.devices = on;
            q.n_gpu_layers = 999;
            q.load_mode = LLAMA_LOAD_MODE_NONE;
        }
        dm = llama_model_load_from_file(argv[2], q);
    }
    if (!m || !dm) return 3;
    std::vector<std::string> names;
    std::stringstream ss(argv[4]);
    std::string nm;
    size_t longest = 0;
    while (std::getline(ss, nm, ';')) {
        names.push_back(nm);
        longest = std::max(longest, load<int>(ref + "/" + nm + ".ids").size());
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) longest + steps + 64;
    cp.n_batch = std::max(2048, (int) longest);
    cp.n_ubatch = 2048;
    cp.n_outputs_max = 8;
    cp.n_threads = cp.n_threads_batch = 12;
    llama_context* c = llama_init_from_model(m, cp);
    if (!c) return 5;
    const int nl = llama_model_target_layer_ids_n(dm), W = llama_model_n_embd(m),
              top = llama_model_dflash_selector_top_k(dm);
    const auto* ids = llama_model_target_layer_ids(dm);
    const llama_token mask = llama_vocab_mask(llama_model_get_vocab(dm));
    for (int l = 0; l < nl; ++l) llama_set_embeddings_layer_inp(c, ids[l], true);
    auto dc = cp;
    dc.ctx_other = c;
    dc.n_batch = dc.n_ubatch = 512;
    if (dev) {
        dc.cb_eval = on_node;
        dc.offload_kqv = true;
        dc.op_offload = true;
    }
    llama_context* d = llama_init_from_model(dm, dc);
    if (!d) return 6;
    llama_set_embeddings_nextn(d, true, false);
    llama_set_causal_attn(d, true);
    auto* db = llama_batch_ext_init(d);
    auto add = [&](int i, int p) {
        const llama_pos pp[4] = {p, p, p, 0};
        return i >= 0 && llama_batch_ext_set_pos(db, i, pp) && llama_batch_ext_set_output_logits(db, i, false);
    };
    std::vector<float> fb;
    auto inject = [&](int p, int rows) {
        const size_t st = size_t(nl) * W;
        for (int s = 0; s < rows; s += 512) {
            const int n = std::min(512, rows - s);
            fb.resize(n * st);
            for (int l = 0; l < nl; ++l) {
                const float* src = llama_get_embeddings_layer_inp(c, ids[l]);
                if (!src) return false;
                for (int j = 0; j < n; ++j) memcpy(&fb[j * st + l * W], src + size_t(j + s) * W, W * 4);
            }
            llama_batch_ext_clear(db);
            for (int j = 0; j < n; ++j)
                if (!add(llama_batch_ext_add_embd(db, 0, {&fb[j * st], 1, st}), p + s + j)) return false;
            if (llama_process(d, LLAMA_PROCESS_TYPE_DECODE, db)) return false;
            llama_synchronize(d);
        }
        return true;
    };
    printf("mask token %d, top %d, layers", mask, top);
    for (int l = 0; l < nl; ++l) printf(" %d", ids[l]);
    printf("\n");
    if (dev)
        for (auto& n :
             names) { // timing: each token gets a draft of 3 or 7 guesses, every other one split into layers and head
            auto t = load<int>(ref + "/" + n + ".ids"), g = load<int>(ref + "/" + n + ".greedy");
            if (llama_decode(c, llama_batch_get_one(t.data(), (int) t.size())) || !inject(0, (int) t.size())) return 7;
            std::vector<double> whole[8], body[8], head[8], feat;
            int right[8] = {}, asked[8] = {};
            for (int i = 0; i < steps; ++i) {
                const int pos = (int) t.size() + i, k = i % 4 < 2 ? 3 : 7;
                split = i & 1;
                llama_synchronize(c);
                const double t0 = now_ms();
                llama_batch_ext_clear(db);
                for (int j = 0; j <= k; ++j)
                    if (!add(llama_batch_ext_add_token(db, 0, j ? mask : g[i]), pos + j)) return 9;
                if (llama_process(d, LLAMA_PROCESS_TYPE_DECODE, db)) return 9;
                const float* L = llama_get_embeddings_nextn(d);
                if (!L) return 9;
                const double t1 = now_ms();
                if (i >= 8) {
                    if (split) {
                        body[k].push_back(t_body - t0);
                        head[k].push_back(t1 - t_body);
                    } else
                        whole[k].push_back(t1 - t0);
                }
                int prev = 0;
                bool ok = true;
                for (int j = 1; j <= k; ++j) {
                    const float *row = L + j * W, *sc = row + (1 + prev) * top;
                    prev = int(std::max_element(sc, sc + top) - sc);
                    if (i + j < (int) g.size()) {
                        ok = ok && (int) row[prev] == g[i + j];
                        right[k] += ok;
                    }
                }
                ++asked[k];
                split = false;
                if (!llama_memory_seq_rm(llama_get_memory(d), 0, pos, -1) ||
                    llama_decode(c, llama_batch_get_one(&g[i], 1)))
                    return 7;
                llama_synchronize(c);
                const double t2 = now_ms();
                if (!inject(pos, 1)) return 8;
                if (i >= 8) feat.push_back(now_ms() - t2);
            }
            for (int k : {3, 7})
                printf("%s draft on %s, %d guesses: %.2f ms (layers %.2f, output head and selector %.2f), %.2f tokens "
                       "per pass\n",
                       n.c_str(), dev, k, median(whole[k]), median(body[k]), median(head[k]),
                       1 + double(right[k]) / asked[k]);
            printf("  reading one token's features: %.2f ms\n", median(feat));
            llama_memory_clear(llama_get_memory(c), true);
            llama_memory_clear(llama_get_memory(d), true);
        }
    else
        for (auto& n : names) {
            auto t = load<int>(ref + "/" + n + ".ids"), g = load<int>(ref + "/" + n + ".greedy");
            std::vector<int> out;
            std::vector<float> prob, lat;
            if (llama_decode(c, llama_batch_get_one(t.data(), (int) t.size()))) return 7;
            if (!inject(0, (int) t.size())) return 8;
            int kept = 0, calls = 0;
            double sum[8] = {};
            for (int i = 0; i < steps; ++i) {
                const int pos = (int) t.size() + i;
                llama_batch_ext_clear(db);
                for (int j = 0; j <= K; ++j)
                    if (!add(llama_batch_ext_add_token(db, 0, j ? mask : g[i]), pos + j)) return 9;
                if (llama_process(d, LLAMA_PROCESS_TYPE_DECODE, db)) return 9;
                const float* L = llama_get_embeddings_nextn(d);
                if (!L) return 9;
                if (!i) lat.assign(L, L + size_t(W) * (K + 1));
                int prev = 0, right = 0;
                bool ok = true;
                for (int j = 1; j <= K; ++j) {
                    const float *row = L + j * W, *sc = row + (1 + prev) * top;
                    prev = int(std::max_element(sc, sc + top) - sc);
                    double z = 0;
                    for (int l = 0; l < top; ++l) z += std::exp(sc[l] - sc[prev]);
                    out.push_back((int) row[prev]);
                    prob.push_back(float(1 / z));
                    if (i + j < (int) g.size()) {
                        ok = ok && out.back() == g[i + j];
                        right += ok;
                    }
                }
                if (i + K < (int) g.size()) {
                    ++calls;
                    for (int k = 1; k <= K; ++k) sum[k] += 1 + std::min(right, k);
                }
                if (!llama_memory_seq_rm(llama_get_memory(d), 0, pos, -1)) return 10;
                if (llama_decode(c, llama_batch_get_one(&g[i], 1))) return 7;
                if (!inject(pos, 1)) return 8;
            }
            save(ref + "/" + n + ".drafts", out);
            save(ref + "/" + n + ".dprob", prob);
            save(ref + "/" + n + ".lattice", lat);
            printf("%-13s %d starting points; tokens per pass with k guesses:", n.c_str(), steps);
            for (int k = 1; k <= K; ++k) printf(" %.2f", sum[k] / calls);
            printf("\n");
            llama_memory_clear(llama_get_memory(c), true);
            llama_memory_clear(llama_get_memory(d), true);
        }
    puts("reference complete");
    return 0;
}
