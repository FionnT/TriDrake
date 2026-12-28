// ref-image - reference values for pictures: llama.cpp's image encoder (mtmd) and its model, both on the CPU.
// For every case: the pixels as the encoder gets them, its first and last inner results, one vector per piece of the picture, the tokens of the
// prompt, the scores of every token after the picture, and a greedy answer.
// usage: ref-image <model.gguf | -> <mmproj.gguf> <out folder> <gen> <name=picture|question> ...      "-": only the encoder
#define NOMINMAX
#include <windows.h>
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;

// mtmd names pictures by their hash, which nobody reads here
extern "C" void sha256_hash(unsigned char* out, const unsigned char*, size_t) {
    memset(out, 0, 32);
}

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static std::map<std::string, std::vector<float>> g_kept;

static void keep(const ggml_tensor* t) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return;
    std::vector<float>& v = g_kept[t->name];
    v.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
}

static bool cb(ggml_tensor* t, bool ask, void*) {
    static const char* const WANTED[] = {"inp_pos_emb", "layer_out-0", "ffn_out-0", "attn_out-0", "layer_out-26"};
    bool wanted = false;
    for (const char* w : WANTED) wanted |= !strcmp(t->name, w);
    ggml_tensor* pixels = nullptr;
    for (ggml_tensor* s : t->src)
        if (s && !strcmp(s->name, "inp_raw")) pixels = s;
    if (ask) return wanted || pixels;
    if (wanted) keep(t);
    if (pixels) keep(pixels);
    return true;
}

template <class T> static void save(const std::string& p, const std::vector<T>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    fwrite(v.data(), sizeof(T), v.size(), f);
    fclose(f);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 6) return 1;
    const std::string out = argv[3];
    const int gen = atoi(argv[4]);
    const bool only_encoder = !strcmp(argv[1], "-");
    auto log = [](ggml_log_level l, const char* s, void*) {
        if (l >= GGML_LOG_LEVEL_WARN) fputs(s, stderr);
    };
    llama_log_set(log, nullptr);
    mtmd_helper_log_set(log, nullptr);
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
    mp.vocab_only = only_encoder;
    llama_model* m = llama_model_load_from_file(only_encoder ? getenv("TRIDRAKE_MODEL") : argv[1], mp);
    if (!m) return 3;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_context* c = nullptr;
    if (!only_encoder) {
        auto cp = llama_context_default_params();
        cp.n_ctx = 8192;
        cp.n_batch = cp.n_ubatch = 2048;
        cp.n_outputs_max = 256;
        cp.n_threads = cp.n_threads_batch = 12;
        if (!(c = llama_init_from_model(m, cp))) return 4;
    }
    auto vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.n_threads = 12;
    vp.warmup = false;
    vp.cb_eval = cb;
    mtmd_context* v = mtmd_init_from_file(argv[2], m, vp);
    if (!v) return 5;

    for (int a = 5; a < argc; ++a) {
        const std::string s = argv[a];
        const size_t eq = s.find('='), bar = s.find('|');
        if (eq == std::string::npos || bar == std::string::npos) return 6;
        const std::string name = s.substr(0, eq), file = s.substr(eq + 1, bar - eq - 1), base = out + "/" + name;
        const std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() + s.substr(bar + 1) +
                                   "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto picture = mtmd_helper_bitmap_init_from_file(v, file.c_str(), false, mtmd_helper_init_opt_default());
        if (!picture.bitmap) return 7;
        mtmd_input_text text{prompt.c_str(), prompt.size(), true, true};
        const mtmd_bitmap* bitmaps[1] = {picture.bitmap};
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        if (mtmd_tokenize(v, chunks, &text, bitmaps, 1)) return 8;
        if (c) llama_memory_clear(llama_get_memory(c), true);
        std::vector<int> ids, grid;
        std::vector<float> scores;
        llama_pos pos = 0;
        double encode_ms = 0;
        auto decode = [&](const llama_token* t, int n, bool logits) {
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int i = 0; i < n; ++i) {
                b.token[i] = t[i];
                b.pos[i] = pos + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = logits;
            }
            b.n_tokens = n;
            const int e = llama_decode(c, b);
            llama_batch_free(b);
            pos += n;
            return e;
        };
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* k = mtmd_input_chunks_get(chunks, i);
            size_t n = 0;
            if (mtmd_input_chunk_get_type(k) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                const llama_token* t = mtmd_input_chunk_get_tokens_text(k, &n);
                ids.insert(ids.end(), t, t + n);
                const bool after = i > 0;
                if (!c) continue;
                if (decode(t, (int) n, after)) return 9;
                for (size_t j = 0; after && j < n; ++j) {
                    const float* p = llama_get_logits_ith(c, (int) j);
                    scores.insert(scores.end(), p, p + nv);
                }
                continue;
            }
            n = mtmd_input_chunk_get_n_tokens(k);
            ids.insert(ids.end(), n, 248056);
            const auto* image = mtmd_input_chunk_get_tokens_image(k);
            grid = {(int) mtmd_image_tokens_get_nx(image), (int) mtmd_image_tokens_get_ny(image)};
            g_kept.clear();
            const auto t0 = Clock::now();
            if (mtmd_encode_chunk(v, k)) return 10;
            encode_ms = ms_since(t0);
            const float* e = mtmd_get_output_embd(v);
            save(base + ".vectors", std::vector<float>(e, e + n * 2048));
            for (auto& [what, values] : g_kept) save(base + "." + what, values);
            if (c &&
                mtmd_helper_decode_image_chunk(v, c, k, const_cast<float*>(e), pos, 0, 2048, &pos, nullptr, nullptr))
                return 11;
        }
        save(base + ".ids", ids);
        save(base + ".grid", grid);
        printf("%-10s %d x %d pieces, encoded in %.1f s, %d tokens\n", name.c_str(), grid[0], grid[1], encode_ms / 1e3,
               (int) ids.size());
        if (!c) continue;
        save(base + ".scores", scores);
        std::vector<llama_token> answer;
        const float* p = llama_get_logits_ith(c, -1);
        std::string said;
        for (int i = 0; i < gen; ++i) {
            const llama_token next = llama_token(std::max_element(p, p + nv) - p);
            answer.push_back(next);
            char piece[256];
            const int len = llama_token_to_piece(llama_model_get_vocab(m), next, piece, sizeof piece, 0, true);
            said.append(piece, std::max(0, len));
            if (llama_vocab_is_eog(llama_model_get_vocab(m), next) || decode(&next, 1, true)) break;
            p = llama_get_logits_ith(c, -1);
        }
        save(base + ".greedy", answer);
        printf("  position after the prompt %d; %s\n", (int) pos - (int) answer.size(), said.c_str());
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(picture.bitmap);
    }
    puts("reference complete");
    return 0;
}
