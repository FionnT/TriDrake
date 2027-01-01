#include "model/weights.h"
#include "base/leave.h"
#include "base/wide.h"
#include "model/formats.h"
#include "model/ngram.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace tridrake {

void Model::open(const std::string& path) {
    ggml_context* shapes = nullptr;
    gguf_init_params gp = {true, &shapes};
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        leave(2);
    }
    HANDLE f = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr),
           h = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t* b = h ? (const uint8_t*) MapViewOfFile(h, FILE_MAP_READ, 0, 0, 0) : nullptr;
    auto pieces = std::make_shared<FilePieces>();
    LARGE_INTEGER size = {};
    if (!b || !GetFileSizeEx(f, &size) || !pieces->open(path)) {
        fputs("cannot map the model\n", stderr);
        leave(2);
    }
    const int k = (int) files.size();
    files.push_back({g, b, path, shapes, uint64_t(size.QuadPart), std::move(pieces)});
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) where[gguf_get_tensor_name(g, i)] = {k, i};
}

Mat Model::mat(const std::string& k, int n) const {
    const auto [t, data] = tensor(k);
    if (!t) {
        fprintf(stderr, "missing tensor %s\n", k.c_str());
        leave(2);
    }
    Mat m;
    m.type = t->type;
    m.n = n;
    m.p = data;
    m.rb = ggml_row_size(m.type, n);
    m.rows = int(ggml_nbytes(t) / m.rb);
    const auto* kernel = ggml_get_type_traits_cpu(m.type);
    m.dot = kernel->vec_dot;
    m.pair = (int) kernel->nrows;
    m.q8k = kernel->vec_dot_type == GGML_TYPE_Q8_K;
    if (m.type == GGML_TYPE_Q4_1) {
        m.dot = dot_q41;
        m.pair = 1;
    }
    return m;
}

const float* Model::vec(const std::string& k) const {
    Mat m = mat(k, 1);
    if (m.type != GGML_TYPE_F32) {
        fprintf(stderr, "%s is not F32\n", k.c_str());
        leave(2);
    }
    return (const float*) m.p;
}

std::vector<float> Model::flip4(const Mat& m, int ch) {
    std::vector<float> o(4 * ch);
    for (int c = 0; c < ch; ++c)
        for (int k = 0; k < 4; ++k)
            o[k * ch + c] = m.type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t*) m.p)[c * 4 + k])
                                                    : ((const float*) m.p)[c * 4 + k];
    return o;
}

// "...-00001-of-00003.gguf" stands for three files
static std::vector<std::string> all_parts(const std::string& path) {
    constexpr size_t TAIL = 20; // 00001-of-00003.gguf and the dash before it
    int one = 0, count = 0, read = 0;
    if (path.size() < TAIL ||
        sscanf_s(path.c_str() + path.size() - TAIL, "-%5d-of-%5d.gguf%n", &one, &count, &read) != 2 || read != TAIL)
        return {path};
    std::vector<std::string> v;
    for (int i = 1; i <= count; ++i) {
        char number[8];
        snprintf(number, sizeof number, "%05d", i);
        v.push_back(std::string(path).replace(path.size() - TAIL + 1, 5, number));
    }
    return v;
}

// The originals are read and not touched where the file is mapped: they would stay in RAM, 0.7 GB, although nobody needs them any more.
void Model::convert() {
    struct Work {
        const ggml_tensor* from;
        const uint8_t* in;
        const ggml_tensor* to;
        uint8_t* out;
        int64_t row;
    };

    std::vector<Work> work;
    constexpr int64_t PIECE = 256; // rows
    ggml_init_params ip = {ggml_tensor_overhead() * where.size(), nullptr, true};
    ggml_context* shapes = ggml_init(ip);
    for (const auto& [name, at] : where) {
        if (name.compare(0, 4, "blk.") == 0 && atoi(name.c_str() + 4) >= N_LAYER) continue; // layers that only draft
        const auto [t, data] = tensor(name);
        const ggml_type type = working_type(name, t->type);
        if (type == t->type) continue;
        Made& m = made[name];
        ggml_tensor* x = ggml_new_tensor(shapes, type, ggml_n_dims(t), t->ne);
        m.data.resize(ggml_nbytes(x));
        for (int64_t r = 0; r < ggml_nrows(t); r += PIECE) work.push_back({t, data, x, m.data.data(), r});
        m.shape = x;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> good{true};
    std::vector<std::thread> th;
    for (int k = 0; k < 12 && !work.empty(); ++k)
        th.emplace_back([&] {
            std::vector<uint8_t> file;
            for (size_t i; (i = next++) < work.size();) {
                const Work& w = work[i];
                const int n = (int) w.from->ne[0];
                const int64_t rows = std::min(PIECE, ggml_nrows(w.from) - w.row);
                file.resize(size_t(rows) * w.from->nb[1]);
                if (!read(w.in + w.row * w.from->nb[1], file.size(), file.data())) good = false;
                convert_rows(w.from->type, file.data(), w.to->type, w.out + w.row * w.to->nb[1], rows, n);
            }
        });
    for (auto& t : th) t.join();
    if (!good) {
        fputs("the model file cannot be read\n", stderr);
        leave(2);
    }
}

std::string cut_off(const gguf_context* g, uint64_t size) {
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const uint64_t at = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
        if (at > size || gguf_get_tensor_size(g, i) > size - at) return gguf_get_tensor_name(g, i);
    }
    return {};
}

// What load() needs and a file of this model does not have: names, sizes and the vocabulary
static std::string misfit(const Model& M) {
    std::string bad;
    auto need = [&](const std::string& name, auto&& fits) {
        if (!bad.empty()) return;
        const auto it = M.where.find(name);
        if (it == M.where.end())
            bad = "it has no " + name;
        else if (!fits(gguf_get_tensor_ne(M.files[it->second.first].g, it->second.second)))
            bad = name + " has another size";
    };
    auto matrix = [&](const std::string& name, int64_t inputs, int64_t rows, int64_t count = 1) {
        need(name, [&](const int64_t* n) { return n[0] == inputs && n[1] == rows && n[2] == count && n[3] == 1; });
    };
    // in any shape: files may have the four streams in one row or in four
    auto values = [&](const std::string& name, int64_t count) {
        need(name, [&](const int64_t* n) { return n[0] * n[1] * n[2] * n[3] == count; });
    };
    constexpr int STREAMS = N_STREAM * N_EMBD, HEADS = N_Q_HEAD * HEAD_DIM, KV = N_KV_HEAD * HEAD_DIM, CONV = 8192;
    matrix("token_embd.weight", N_EMBD, N_VOCAB);
    need("per_layer_token_embd.weight",
         [](const int64_t* n) { return n[0] == NGRAM_WIDTH && n[1] >= NGRAM_TABLE && n[2] == 1 && n[3] == 1; });
    for (int l = 0; l < N_LAYER; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* part : {"hc_attn_", "hc_ffn_"}) {
            values(b + part + "norm.weight", STREAMS);
            matrix(b + part + "down_inject.weight", STREAMS, N_LOW + N_STREAM);
            matrix(b + part + "up.weight", N_LOW, STREAMS);
        }
        matrix(b + "ffn_gate_inp.weight", N_EMBD, N_EXPERT);
        values(b + "ffn_gate_inp_shexp.weight", N_EMBD);
        for (const char* up : {"ffn_gate_", "ffn_up_"}) {
            matrix(b + up + "exps.weight", N_EMBD, N_FF, N_EXPERT);
            matrix(b + up + "shexp.weight", N_EMBD, N_FF);
        }
        matrix(b + "ffn_down_exps.weight", N_FF, N_EMBD, N_EXPERT);
        matrix(b + "ffn_down_shexp.weight", N_FF, N_EMBD);
        if (is_sparse(l)) {
            matrix(b + "attn_q.weight", N_EMBD, 2 * HEADS); // with the gate
            matrix(b + "attn_k.weight", N_EMBD, KV);
            matrix(b + "attn_v.weight", N_EMBD, KV);
            matrix(b + "attn_output.weight", HEADS, N_EMBD);
            matrix(b + "indexer.q_proj.weight", N_EMBD, 4 * 128);
            matrix(b + "indexer.k_proj.weight", N_EMBD, 128);
            for (const char* norm : {"attn_q_norm.weight", "attn_k_norm.weight"}) values(b + norm, HEAD_DIM);
            for (const char* norm : {"indexer.q_norm.weight", "indexer.k_norm.weight"}) values(b + norm, 128);
        } else {
            matrix(b + "attn_qkv_gate.weight", N_EMBD, CONV + 4096);
            matrix(b + "ssm_beta_alpha.weight", N_EMBD, 2 * 32);
            matrix(b + "ssm_out.weight", 4096, N_EMBD);
            matrix(b + "ssm_conv1d.weight", 4, CONV);
            for (const char* each_head : {"ssm_dt.bias", "ssm_a"}) values(b + each_head, 32);
            values(b + "ssm_norm.weight", 128);
        }
    }
    matrix("blk.1.ple_key.weight", N_EMBD, STREAMS);
    matrix("blk.1.ple_value.weight", N_EMBD, N_EMBD);
    for (const char* norm : {"key", "query", "conv"})
        values(std::string("blk.1.ple_norm_") + norm + ".weight", STREAMS);
    values("blk.1.ple_conv1d.weight", 4 * CONV);
    values("output_hc_norm.weight", STREAMS);
    matrix("output_hc_down.weight", STREAMS, N_LOW);
    matrix("output_hc_up.weight", N_LOW, STREAMS);
    matrix("output.weight", N_EMBD, N_VOCAB);

    const gguf_context* const g = M.files[0].g;
    const int64_t words = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (bad.empty() && (words < 0 || gguf_get_kv_type(g, words) != GGUF_TYPE_ARRAY ||
                        gguf_get_arr_type(g, words) != GGUF_TYPE_STRING || gguf_get_arr_n(g, words) != N_VOCAB))
        bad = "it has another vocabulary";
    return bad;
}

// Nobody checks this again: a tensor that is shorter than load() and the processors expect would be read past its end.
std::string Model::problem() const {
    for (const File& f : files)
        if (const std::string name = cut_off(f.g, f.size); !name.empty())
            return f.path + " is not complete: " + name + " is cut off";
    for (const auto& [name, at] : where)
        if (const ggml_type t = gguf_get_tensor_type(files[at.first].g, at.second); !supported(t))
            return files[at.first].path + " has weights in " + ggml_type_name(t) +
                   ", a format that TriDrake does not support: " + name;
    const std::string bad = misfit(*this);
    return bad.empty() ? bad : files[0].path + " is not a file of Qwen4-35B-A3B: " + bad;
}

// the tables of embeddings are read by row, and layers beyond the last only make drafts
static bool always_used(const std::string& name) {
    return name.find("token_embd") == std::string::npos &&
           (name.compare(0, 4, "blk.") || atoi(name.c_str() + 4) < N_LAYER);
}

void Model::load(const std::string& path) {
    ggml_cpu_init();
    for (const std::string& part : all_parts(path)) open(part);
    if (const std::string s = problem(); !s.empty()) {
        fprintf(stderr, "%s\n", s.c_str());
        leave(2);
    }
    convert();
    for (const auto& [name, at] : where) {
        if (!always_used(name) || name.find("_exps.") != std::string::npos) continue;
        const ggml_type type = tensor(name).first->type;
        minimums |= type == GGML_TYPE_Q4_1;
        eight_bits |= type == GGML_TYPE_Q8_0 && name.find("hc_") == std::string::npos && name != "output.weight";
    }
    for (int l = 0; l < N_LAYER; ++l) {
        Layer& y = L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        y.sparse = l % 4 == 3;
        for (int k = 0; k < 2; ++k) {
            const std::string h = b + (k ? "hc_ffn_" : "hc_attn_");
            y.hc_norm[k] = vec(h + "norm.weight");
            y.hc_down[k] = mat(h + "down_inject.weight", N_STREAM * N_EMBD);
            y.hc_up[k] = mat(h + "up.weight", N_LOW);
        }
        y.router = mat(b + "ffn_gate_inp.weight", N_EMBD);
        y.shared_weight = vec(b + "ffn_gate_inp_shexp.weight");
        y.gate = mat(b + "ffn_gate_exps.weight", N_EMBD);
        y.up = mat(b + "ffn_up_exps.weight", N_EMBD);
        y.down = mat(b + "ffn_down_exps.weight", N_FF);
        y.shared_gate = mat(b + "ffn_gate_shexp.weight", N_EMBD);
        y.shared_up = mat(b + "ffn_up_shexp.weight", N_EMBD);
        y.shared_down = mat(b + "ffn_down_shexp.weight", N_FF);
        if (y.sparse) {
            y.q = mat(b + "attn_q.weight", N_EMBD);
            y.k = mat(b + "attn_k.weight", N_EMBD);
            y.v = mat(b + "attn_v.weight", N_EMBD);
            y.out = mat(b + "attn_output.weight", 4096);
            y.index_q = mat(b + "indexer.q_proj.weight", N_EMBD);
            y.index_k = mat(b + "indexer.k_proj.weight", N_EMBD);
            y.q_norm = vec(b + "attn_q_norm.weight");
            y.k_norm = vec(b + "attn_k_norm.weight");
            y.index_q_norm = vec(b + "indexer.q_norm.weight");
            y.index_k_norm = vec(b + "indexer.k_norm.weight");
        } else {
            y.qkv_gate = mat(b + "attn_qkv_gate.weight", N_EMBD);
            y.beta_alpha = mat(b + "ssm_beta_alpha.weight", N_EMBD);
            y.out = mat(b + "ssm_out.weight", 4096);
            y.conv = flip4(mat(b + "ssm_conv1d.weight", 4), 8192);
            y.delta_bias = vec(b + "ssm_dt.bias");
            y.log_decay = vec(b + "ssm_a");
            y.out_norm = vec(b + "ssm_norm.weight");
        }
    }
    headnorm = vec("output_hc_norm.weight");
    headdown = mat("output_hc_down.weight", N_STREAM * N_EMBD);
    headup = mat("output_hc_up.weight", N_LOW);
    output = mat("output.weight", N_EMBD);
    embd = mat("token_embd.weight", N_EMBD);
    ngram = mat("per_layer_token_embd.weight", 128);
    embd_f = ggml_get_type_traits(embd.type)->to_float;
    pkey = mat("blk.1.ple_key.weight", N_EMBD);
    pval = mat("blk.1.ple_value.weight", N_EMBD);
    pnk = vec("blk.1.ple_norm_key.weight");
    pnq = vec("blk.1.ple_norm_query.weight");
    pnc = vec("blk.1.ple_norm_conv.weight");
    pconv = flip4(mat("blk.1.ple_conv1d.weight", 4), 8192);
    const int64_t kid = gguf_find_key(files[0].g, "tokenizer.ggml.tokens");
    if (kid >= 0)
        for (size_t i = 0; i < gguf_get_arr_n(files[0].g, kid); ++i)
            vocab.push_back(gguf_get_arr_str(files[0].g, kid, i));
}

std::pair<const ggml_tensor*, const uint8_t*> Model::tensor(const std::string& name) const {
    if (auto m = made.find(name); m != made.end()) return {m->second.shape, m->second.data.data()};
    auto it = where.find(name);
    if (it == where.end()) return {nullptr, nullptr};
    const File& f = files[it->second.first];
    return {ggml_get_tensor(f.shapes, name.c_str()),
            f.base + gguf_get_data_offset(f.g) + gguf_get_tensor_offset(f.g, it->second.second)};
}

bool Model::read(const uint8_t* from, size_t bytes, void* to) const {
    for (const File& f : files)
        if (from >= f.base && from < f.base + f.size) return f.pieces->read(uint64_t(from - f.base), bytes, to);
    memcpy(to, from, bytes); // a weight that was converted
    return true;
}

void Model::ngram_read(const int64_t* rows, size_t count, uint8_t* to) const {
    for (const File& f : files) {
        if (ngram.p < f.base || ngram.p >= f.base + f.size) continue;
        std::vector<FilePieces::Piece> pieces(count);
        const uint64_t first = uint64_t(ngram.p - f.base);
        for (size_t i = 0; i < count; ++i)
            pieces[i] = {first + uint64_t(rows[i]) * ngram.rb, to + i * ngram.rb, (uint32_t) ngram.rb};
        if (f.pieces->read(pieces.data(), count)) return;
    }
    fputs("the model file cannot be read\n", stderr);
    memset(to, 0, count * ngram.rb);
    rows_missing = true;
}

int Model::share_layer(int l, const std::map<std::string, TilesAt>& at, bool verify) {
    int bad = 0;
    Layer& y = L[l];
    const std::string b = "blk." + std::to_string(l) + ".ffn_";

    struct {
        const char* n;
        Mat* m;
        Tiles* t;
        int in, rows;
    } w[] = {{"gate_exps.weight", &y.gate, &y.gate_tiles, N_EMBD, N_FF},
             {"up_exps.weight", &y.up, &y.up_tiles, N_EMBD, N_FF},
             {"down_exps.weight", &y.down, &y.down_tiles, N_FF, N_EMBD}};

    for (auto& x : w) {
        auto it = at.find(b + x.n);
        if (it == at.end()) {
            ++bad;
            continue;
        }
        *x.t = make_tiles(it->second.p, tile_type(x.m->type), x.in);
        x.t->pairs = it->second.pairs;
        if (!verify) continue;
        std::vector<uint8_t> strip(x.t->strip);
        for (int k = 0; k < 6; ++k) {
            const int ex = (k * 97 + l * 13) % N_EXPERT, st = (k * 7 + l) % (x.rows / 32),
                      kt = (k * 11 + l * 3) % (x.in / 32);
            pack_strip(x.m->type, x.m->p + (size_t(ex) * x.rows + st * 32) * x.m->rb, x.m->rb, x.in, strip.data());
            if (x.t->pairs) pair_up(strip.data(), x.t->kt);
            bad += memcmp(&strip[kt * x.t->bytes],
                          x.t->p + (size_t(ex) * (x.rows / 32) + st) * x.t->strip + kt * x.t->bytes, x.t->bytes) != 0;
        }
    }
    return bad;
}

bool Model::share(const std::map<std::string, TilesAt>& at, int from, int to, bool verify) {
    int bad = 0;
    for (int l = from; l < to; ++l) bad += share_layer(l, at, verify);
    if (bad) {
        fprintf(stderr, "%d sample tiles of the experts differ from the file\n", bad);
        for (int l = from; l < to; ++l) L[l].gate_tiles = L[l].up_tiles = L[l].down_tiles = {};
    }
    return !bad;
}

void Model::tile_here(int from, int to) {
    std::map<std::string, TilesAt> at;

    struct W {
        const Mat* m;
        uint8_t* o;
        int in, rows;
    };

    std::vector<W> w;
    for (int l = from; l < to; ++l) {
        Layer& y = L[l];
        const std::string b = "blk." + std::to_string(l) + ".ffn_";

        struct {
            const char* n;
            Mat* m;
            int in, rows;
        } q[] = {{"gate_exps.weight", &y.gate, N_EMBD, N_FF},
                 {"up_exps.weight", &y.up, N_EMBD, N_FF},
                 {"down_exps.weight", &y.down, N_FF, N_EMBD}};

        for (auto& x : q) {
            const size_t n = tile_bytes(tile_type(x.m->type)) * (x.in / 32) * (x.rows / 32) * N_EXPERT;
            auto* o = (uint8_t*) VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!o) {
                fputs("out of memory\n", stderr);
                leave(3);
            }
            at[b + x.n] = {o};
            w.push_back({x.m, o, x.in, x.rows});
        }
    }
    std::atomic<int> nx{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 16; ++t)
        th.emplace_back([&] {
            std::vector<uint8_t> file;
            for (int i; (i = nx++) < (int) w.size() * N_EXPERT;) {
                const W& q = w[i / N_EXPERT];
                const int ex = i % N_EXPERT;
                const size_t strip = tile_bytes(tile_type(q.m->type)) * (q.in / 32);
                uint8_t* o = q.o + size_t(ex) * strip * (q.rows / 32);
                file.resize(size_t(q.rows) * q.m->rb);
                if (!read(q.m->p + ex * file.size(), file.size(), file.data())) {
                    fputs("the model file cannot be read\n", stderr);
                    leave(2);
                }
                for (int s = 0; s < q.rows / 32; ++s, o += strip)
                    pack_strip(q.m->type, &file[size_t(s) * 32 * q.m->rb], q.m->rb, q.in, o);
            }
        });
    for (auto& t : th) t.join();
    share(at, from, to);
}

ggml_type Model::tiles_of(const ggml_tensor* t, bool expert) const {
    const ggml_type tiles = tile_type(t->type);
    return tiles == GGML_TYPE_Q4_0 && !expert && minimums ? GGML_TYPE_Q4_K : tiles;
}

bool Model::rows_will_do() const {
    auto fast = [](const Mat& m) { // the others have only ggml's kernels, a row at a time
        return m.type == GGML_TYPE_Q4_K || m.type == GGML_TYPE_Q5_K || m.type == GGML_TYPE_Q6_K;
    };
    return std::all_of(std::begin(L), std::end(L),
                       [&](const Layer& y) { return fast(y.gate) && fast(y.up) && fast(y.down); });
}

std::string Model::rounded() const {
    std::string s;
    for (const Layer& y : L)
        for (const Mat* m : {&y.gate, &y.up, &y.down})
            if (!tiles_are_exact(m->type) && s.find(ggml_type_name(m->type)) == std::string::npos)
                s += (s.empty() ? "" : ", ") + std::string(ggml_type_name(m->type));
    return s;
}

double Model::shared_gb(int from, int to, bool experts) const {
    double bytes = 0;
    for (const auto& [name, at] : where) {
        if (!always_used(name)) continue;
        const int layer = name.compare(0, 4, "blk.") ? N_LAYER - 1 : atoi(name.c_str() + 4);
        if (layer < from || layer >= to) continue;
        const ggml_tensor* t = tensor(name).first;
        const bool expert = name.find("_exps.") != std::string::npos,
                   tiles = expert || t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q4_1;
        if (!experts && (expert || !name.compare(0, 6, "output"))) continue;
        bytes += tiles ? double(ggml_nelements(t)) / 1024 * tile_bytes(tiles_of(t, expert)) : double(ggml_nbytes(t));
    }
    return bytes / 1e9;
}

void Model::warm() {
    // The vectors of the words are only read into Windows' file cache: they are needed one at a time, but one that has to come from the SSD first
    // costs a millisecond, and the GPU waits for it.
    static const std::string WORDS = "token_embd.weight";
    std::vector<std::pair<const uint8_t*, size_t>> w;
    if (!made.count(WORDS)) w.push_back({tensor(WORDS).second, ggml_nbytes(tensor(WORDS).first)});
    const size_t touched = w.size(); // from here on
    for (auto& [k, v] : where) {
        if (!always_used(k) || made.count(k) || (L[0].gate_tiles && k.find("_exps.") != std::string::npos)) continue;
        const auto [t, data] = tensor(k);
        w.push_back({data, ggml_nbytes(t)});
        gb += w.back().second / 1e9;
    }
    std::atomic<size_t> nx{0};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t)
        th.emplace_back([&] {
            constexpr size_t PART = 4 << 20;
            uint64_t s = 0;
            std::vector<uint8_t> file(
                PART); // reading fills Windows' file cache, so that touching the mapped pages is quick
            for (size_t i; (i = nx++) < w.size();)
                for (size_t at = 0; at < w[i].second; at += PART) {
                    const size_t n = std::min(PART, w[i].second - at);
                    read(w[i].first + at, n, file.data());
                    if (i < touched) continue;
                    for (size_t o = 0; o < n; o += 4096) s += w[i].first[at + o];
                }
            sink += s;
        });
    for (auto& t : th) t.join();
}

void Model::embedding(int token, float* out) const {
    if (!is_piece(token)) return embd_f(embd.p + size_t(token) * embd.rb, out, N_EMBD);
    if (pictures.copy(token, out)) return;
    fprintf(stderr, "a picture is gone that is still needed\n"); // whoever starts a read sees to it that they are there
    memset(out, 0, Pictures::PIECE_BYTES);
}

std::string Model::text(int id) const {
    static std::map<uint32_t, uint8_t> back;
    if (back.empty()) {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            back[keep ? b : 256 + n++] = (uint8_t) b;
        }
    }
    if (id < 0 || id >= (int) vocab.size()) return "?";
    const std::string& s = vocab[id];
    std::string o;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = s[i];
        uint32_t u;
        int len;
        if (c < 0x80) {
            u = c;
            len = 1;
        } else if (c < 0xe0) {
            u = c & 31;
            len = 2;
        } else if (c < 0xf0) {
            u = c & 15;
            len = 3;
        } else {
            u = c & 7;
            len = 4;
        }
        for (int k = 1; k < len; ++k) u = u << 6 | (s[i + k] & 63);
        auto it = back.find(u);
        if (it != back.end())
            o += (char) it->second;
        else
            o += s.substr(i, len);
        i += len;
    }
    return o;
}

} // namespace tridrake
