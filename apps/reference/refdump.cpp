// refdump - reference values from stock llama.cpp on the CPU, for checking the TriDrake engine.
// For every text: token ids and greedy continuation. For the first text also the inner tensors of a 9-token pass and of the next 1-token pass.
// For the last text: probability of each next token over 256 tokens (perplexity).
// usage: refdump <model.gguf> <out folder> <gen> <text files separated by ;  each may end in @N to cut to N tokens> [quick]
//   nll: only the probability of every next token, whole texts, with batches of 256 and again of 32 (llama.cpp against itself, as the noise floor)
#define NOMINMAX
#include <windows.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static bool g_on = false;
static FILE* g_f = nullptr;
static int g_n = 0;

static bool want(const char* name) {
    static const std::set<std::string> S = {"ple_embd",
                                            "ple_gated_value",
                                            "ple_conv_out",
                                            "hc_mixed",
                                            "beta_sigmoid",
                                            "gate",
                                            "q_conv_predelta",
                                            "k_conv_predelta",
                                            "v_conv",
                                            "final_output",
                                            "linear_attn_out",
                                            "Qcur",
                                            "Kcur",
                                            "attn_pregate",
                                            "attn_output",
                                            "ffn_moe_topk",
                                            "ffn_moe_weights_norm",
                                            "ffn_out",
                                            "l_last",
                                            "result_norm",
                                            "result_output"};
    std::string s = name;
    auto d = s.find_last_of('-');
    if (d != std::string::npos) s = s.substr(0, d);
    return S.count(s) > 0;
}

static bool cb(ggml_tensor* t, bool ask, void*) {
    if (!g_on || !want(t->name)) return !ask;
    if (ask) return true;
    char nm[64] = {};
    strncpy(nm, t->name, 63);
    int32_t h[5] = {(int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3],
                    t->type == GGML_TYPE_I32 ? 1 : 0};
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    fwrite(nm, 1, 64, g_f);
    fwrite(h, 4, 5, g_f);
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                fwrite((const char*) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 4, t->ne[0], g_f);
    ++g_n;
    return true;
}

template <class T> static void save(const std::string& p, const std::vector<T>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    fwrite(v.data(), sizeof(T), v.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 5) return 1;
    const std::string out = argv[2];
    const int gen = atoi(argv[3]);
    const bool quick = argc > 5; // nll mode
    llama_log_set(
        [](ggml_log_level l, const char* s, void*) {
            if (l >= GGML_LOG_LEVEL_WARN) fputs(s, stderr);
        },
        nullptr);
    if (!ggml_backend_load(getenv("NPUHOST_BACKENDS"))) {
        puts("no CPU backend");
        return 2;
    }
    llama_backend_init();
    ggml_backend_dev_t none[1] = {nullptr};
    auto mp = llama_model_default_params();
    mp.use_extra_bufts = false;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 3;
    const llama_vocab* voc = llama_model_get_vocab(m);
    const int nv = llama_vocab_n_tokens(voc);

    struct Text {
        std::string name;
        std::vector<llama_token> tok;
    };

    std::vector<Text> texts;
    std::stringstream ps(argv[4]);
    std::string f;
    int longest = 0;
    while (std::getline(ps, f, ';')) {
        int cut = 0;
        auto at = f.find('@');
        if (at != std::string::npos) {
            cut = atoi(f.c_str() + at + 1);
            f = f.substr(0, at);
        }
        std::ifstream in(f, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string s = ss.str();
        if (s.empty()) {
            printf("empty %s\n", f.c_str());
            return 4;
        }
        Text t;
        t.name = f.substr(f.find_last_of("/\\") + 1);
        t.name = t.name.substr(0, t.name.find('.')) + (cut ? std::to_string(cut) : "");
        t.tok.resize(s.size() + 16);
        int n = llama_tokenize(voc, s.data(), (int) s.size(), t.tok.data(), (int) t.tok.size(), true, true);
        t.tok.resize(cut ? std::min(cut, n) : n);
        longest = std::max(longest, (int) t.tok.size());
        texts.push_back(t);
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = longest + gen + 64;
    cp.n_batch = std::max(2048, longest);
    cp.n_ubatch = 2048;
    cp.n_outputs_max = 256;
    cp.n_threads = cp.n_threads_batch = 12;
    cp.cb_eval = cb;
    llama_context* c = llama_init_from_model(m, cp);
    if (!c) return 5;
    auto mem = llama_get_memory(c);
    auto top = [&](int i) {
        const float* p = llama_get_logits_ith(c, i);
        return llama_token(std::max_element(p, p + nv) - p);
    };
    auto all = [&](const llama_token* t, int n, int pos) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = t[i];
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = n;
        int e = llama_decode(c, b);
        llama_batch_free(b);
        return e;
    };
    if (quick) {
        for (int chunk : {256, 32})
            for (auto& t : texts) {
                llama_memory_clear(mem, true);
                const int N = (int) t.tok.size();
                std::vector<float> nll;
                double s0 = 0;
                auto t0 = Clock::now();
                for (int a = 0; a < N - 1; a += chunk) {
                    const int k = std::min(chunk, N - a);
                    if (all(&t.tok[a], k, a)) return 9;
                    std::vector<float> part(k);
                    std::vector<std::thread> th;
                    for (int w = 0; w < 6; ++w)
                        th.emplace_back([&, w] {
                            for (int i = w; i < k; i += 6) {
                                if (a + i + 1 >= N) continue;
                                const float* p = llama_get_logits_ith(c, i);
                                double mx = *std::max_element(p, p + nv), s = 0;
                                for (int j = 0; j < nv; ++j) s += std::exp(p[j] - mx);
                                part[i] = (float) -(p[t.tok[a + i + 1]] - mx - std::log(s));
                            }
                        });
                    for (auto& x : th) x.join();
                    for (int i = 0; i < k && a + i + 1 < N; ++i) {
                        nll.push_back(part[i]);
                        s0 += part[i];
                    }
                }
                save(out + "/" + t.name + ".nll" + std::to_string(chunk), nll);
                save(out + "/" + t.name + ".ids", t.tok);
                printf("%s batches of %d: perplexity %.4f over %d, %.0f s\n", t.name.c_str(), chunk,
                       std::exp(s0 / nll.size()), (int) nll.size(), ms_since(t0) / 1e3);
            }
        puts("reference complete");
        return 0;
    }
    if (!quick) {
        auto& t = texts[0].tok;
        g_f = fopen((out + "/taps.bin").c_str(), "wb");
        g_on = true;
        if (all(t.data(), 9, 0)) return 6;
        int a = g_n;
        if (all(t.data() + 9, 1, 9)) return 6;
        g_on = false;
        fclose(g_f);
        printf("inner tensors: %d for 9 rows, %d for 1 row\n", a, g_n - a);
        llama_memory_clear(mem, true);
    }
    for (auto& t : texts) {
        auto t0 = Clock::now();
        if (llama_decode(c, llama_batch_get_one(t.tok.data(), (int) t.tok.size()))) return 7;
        std::vector<float> lg(llama_get_logits_ith(c, -1), llama_get_logits_ith(c, -1) + nv);
        llama_token next = top(-1);
        const double pre = ms_since(t0);
        std::vector<llama_token> g;
        std::vector<float> margin;
        t0 = Clock::now();
        for (int i = 0; i < gen; ++i) {
            const float* p = llama_get_logits_ith(c, -1);
            float b1 = -1e9f, b2 = -1e9f;
            for (int k = 0; k < nv; ++k) {
                if (p[k] > b1) {
                    b2 = b1;
                    b1 = p[k];
                } else if (p[k] > b2)
                    b2 = p[k];
            }
            margin.push_back(b1 - b2);
            g.push_back(next);
            if (llama_decode(c, llama_batch_get_one(&next, 1))) return 8;
            next = top(-1);
        }
        save(out + "/" + t.name + ".ids", t.tok);
        save(out + "/" + t.name + ".greedy", g);
        save(out + "/" + t.name + ".margin", margin);
        save(out + "/" + t.name + ".logits", lg);
        printf("%-14s %5d tokens, prefill %.0f t/s, decode %.2f t/s, first ids", t.name.c_str(), (int) t.tok.size(),
               t.tok.size() * 1e3 / pre, gen * 1e3 / ms_since(t0));
        for (int i = 0; i < 8; ++i) printf(" %d", g[i]);
        printf("\n");
        llama_memory_clear(mem, true);
    }
    if (!quick) {
        auto& t = texts.back().tok;
        const int N = 256;
        if (all(t.data(), N, 0)) return 9;
        std::vector<float> nll;
        double s0 = 0;
        for (int i = 0; i < N - 1; ++i) {
            const float* p = llama_get_logits_ith(c, i);
            double mx = *std::max_element(p, p + nv), s = 0;
            for (int k = 0; k < nv; ++k) s += std::exp(p[k] - mx);
            double x = -(p[t[i + 1]] - mx - std::log(s));
            nll.push_back((float) x);
            s0 += x;
        }
        save(out + "/nll.bin", nll);
        printf("perplexity %.4f over %d transitions of %s\n", std::exp(s0 / (N - 1)), N - 1, texts.back().name.c_str());
    }
    puts("reference complete");
    return 0;
}
