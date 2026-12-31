// Model files that are damaged or of another model, and an SSD that fails (model/weights.h)
#include "accel/weights.h"
#include "base/wide.h"
#include "draft/drafter.h"
#include "model/ngram.h"
#include "run/generate.h"
#include "test.h"
#include <filesystem>
#include <map>
#include <memory>

using namespace tridrake;
namespace fs = std::filesystem;

namespace {

// a file that goes away again
struct TempFile {
    fs::path path = fs::temp_directory_path() / ("tridrake-weights-" + std::to_string(GetCurrentProcessId()));

    ~TempFile() {
        std::error_code e;
        fs::remove(path, e);
    }

    std::string name() const { return utf8(path.wstring()); }
};

struct Weight {
    ggml_type type;
    std::vector<int64_t> shape;
};

using Weights = std::map<std::string, Weight>;

// the header of a GGUF file without its weights
struct Header {
    ggml_context* shapes = ggml_init({size_t(4) << 20, nullptr, true});
    gguf_context* g = gguf_init_empty();

    Header() = default;
    Header(const Header&) = delete;
    Header& operator=(const Header&) = delete;

    ~Header() {
        gguf_free(g);
        ggml_free(shapes);
    }

    void add(const std::string& name, const Weight& w) {
        ggml_tensor* const t = ggml_new_tensor(shapes, w.type, (int) w.shape.size(), w.shape.data());
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    }

    // of all weights together
    uint64_t bytes() const {
        const int64_t last = gguf_get_n_tensors(g) - 1;
        return gguf_get_tensor_offset(g, last) + gguf_get_tensor_size(g, last);
    }
};

const std::string TABLE = "per_layer_token_embd.weight";

// all weights of the model in the formats of Unsloth's UD-Q4_K_XL
Weights whole() {
    constexpr ggml_type F32 = GGML_TYPE_F32, Q8 = GGML_TYPE_Q8_0, BF16 = GGML_TYPE_BF16;
    Weights w = {{"token_embd.weight", {GGML_TYPE_IQ4_NL, {2048, 248320}}},
                 {TABLE, {GGML_TYPE_IQ4_NL, {128, 160003584}}},
                 {"output.weight", {GGML_TYPE_Q6_K, {2048, 248320}}},
                 {"output_hc_norm.weight", {F32, {8192}}},
                 {"output_hc_down.weight", {Q8, {8192, 256}}},
                 {"output_hc_up.weight", {Q8, {256, 8192}}},
                 {"blk.1.ple_key.weight", {BF16, {2048, 8192}}},
                 {"blk.1.ple_value.weight", {BF16, {2048, 2048}}},
                 {"blk.1.ple_norm_key.weight", {F32, {8192}}},
                 {"blk.1.ple_norm_query.weight", {F32, {8192}}},
                 {"blk.1.ple_norm_conv.weight", {F32, {8192}}},
                 {"blk.1.ple_conv1d.weight", {GGML_TYPE_F16, {4, 8192}}}};
    for (int l = 0; l < 40; ++l) {
        const Weights common = {{"hc_attn_norm.weight", {F32, {8192}}},
                                {"hc_attn_down_inject.weight", {Q8, {8192, 260}}},
                                {"hc_attn_up.weight", {Q8, {256, 8192}}},
                                {"hc_ffn_norm.weight", {F32, {8192}}},
                                {"hc_ffn_down_inject.weight", {Q8, {8192, 260}}},
                                {"hc_ffn_up.weight", {Q8, {256, 8192}}},
                                {"ffn_gate_inp.weight", {F32, {2048, 256}}},
                                {"ffn_gate_inp_shexp.weight", {F32, {2048}}},
                                {"ffn_gate_exps.weight", {GGML_TYPE_Q4_K, {2048, 512, 256}}},
                                {"ffn_up_exps.weight", {GGML_TYPE_Q5_K, {2048, 512, 256}}},
                                {"ffn_down_exps.weight", {GGML_TYPE_Q6_K, {512, 2048, 256}}},
                                {"ffn_gate_shexp.weight", {Q8, {2048, 512}}},
                                {"ffn_up_shexp.weight", {Q8, {2048, 512}}},
                                {"ffn_down_shexp.weight", {Q8, {512, 2048}}}},
                      sparse = {{"attn_q.weight", {Q8, {2048, 8192}}},
                                {"attn_k.weight", {Q8, {2048, 512}}},
                                {"attn_v.weight", {Q8, {2048, 512}}},
                                {"attn_output.weight", {Q8, {4096, 2048}}},
                                {"attn_q_norm.weight", {F32, {256}}},
                                {"attn_k_norm.weight", {F32, {256}}},
                                {"indexer.q_proj.weight", {BF16, {2048, 512}}},
                                {"indexer.k_proj.weight", {BF16, {2048, 128}}},
                                {"indexer.q_norm.weight", {F32, {128}}},
                                {"indexer.k_norm.weight", {F32, {128}}}},
                      delta = {{"attn_qkv_gate.weight", {Q8, {2048, 12288}}},
                               {"ssm_beta_alpha.weight", {Q8, {2048, 64}}},
                               {"ssm_out.weight", {Q8, {4096, 2048}}},
                               {"ssm_conv1d.weight", {F32, {4, 8192}}},
                               {"ssm_dt.bias", {F32, {32}}},
                               {"ssm_a", {F32, {32}}},
                               {"ssm_norm.weight", {F32, {128}}}};
        for (const Weights* part : {&common, l % 4 == 3 ? &sparse : &delta})
            for (const auto& [name, x] : *part) w["blk." + std::to_string(l) + "." + name] = x;
    }
    return w;
}

// Calls f with a model of these weights in two files, the table in the second one. cut: so many bytes are missing at the end of each
template <class F>
auto with_model(const Weights& w, F&& f, std::pair<uint64_t, uint64_t> cut = {}, size_t words = N_VOCAB) {
    Header parts[2];
    for (const auto& [name, x] : w) parts[name == TABLE].add(name, x);
    std::vector<const char*> vocabulary(words, "word");
    gguf_set_arr_str(parts[0].g, "tokenizer.ggml.tokens", vocabulary.data(), words);
    const auto m = std::make_unique<Model>();
    for (int k = 0; k < 2; ++k) {
        gguf_context* const g = parts[k].g;
        const uint64_t size = parts[k].bytes() - (k ? cut.second : cut.first);
        m->files.push_back({g, nullptr, "part " + std::to_string(k + 1), parts[k].shapes, size, nullptr});
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) m->where[gguf_get_tensor_name(g, i)] = {k, i};
    }
    return f(*m);
}

// what Model::problem says about it
std::string problem_of(const Weights& w, std::pair<uint64_t, uint64_t> cut = {}, size_t words = N_VOCAB) {
    return with_model(w, [](const Model& m) { return m.problem(); }, cut, words);
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

// what Drafter::problem says about a file with these weights, of which so many bytes are missing at the end
std::string draft_problem(const Weights& w, uint64_t missing = 0) {
    const TempFile file;
    Header h;
    for (const auto& [name, x] : w) h.add(name, x);
    if (!gguf_write_to_file(h.g, file.name().c_str(), true)) return "the test cannot write its file";
    fs::resize_file(file.path, fs::file_size(file.path) + h.bytes() - missing);
    return Drafter::problem(file.name());
}

} // namespace

TEST(files_of_the_model_are_accepted_in_all_their_forms) {
    Weights w = whole();
    CHECK(problem_of(w) == "");
    // four bits everywhere, the table in the largest format, norms with a row for each stream, and a layer that only drafts
    for (auto& [name, x] : w)
        if (x.type == GGML_TYPE_Q8_0) x.type = has(name, "hc_") ? GGML_TYPE_BF16 : GGML_TYPE_Q4_0;
    w[TABLE].type = GGML_TYPE_F32;
    w["blk.0.hc_attn_norm.weight"].shape = {2048, 4};
    w["blk.1.ple_conv1d.weight"].shape = {4, 1, 8192};
    w["blk.7.ffn_up_exps.weight"].type = GGML_TYPE_Q2_0;
    w["blk.8.ffn_down_exps.weight"].type = GGML_TYPE_IQ3_S;
    w["blk.40.nextn.eh_proj.weight"] = {GGML_TYPE_Q5_K, {4096, 2048}};
    CHECK(problem_of(w) == "");
}

TEST(matrices_that_get_eight_bits_on_the_gpu_are_counted) {
    Weights w = whole();
    CHECK(with_model(w, DeviceWeights::widened_gb) == 0);
    for (auto& [name, x] : w)
        if (x.type == GGML_TYPE_Q8_0) x.type = GGML_TYPE_Q4_0;
    CHECK(with_model(w, DeviceWeights::widened_gb) == 0);
    auto widened =
        [&](const char*
                eight) { // if only these have 8 bits; in millions of weights, for which it takes 34 instead of 18 bytes for 32
            Weights some = w;
            for (auto& [name, x] : some)
                if (has(name, eight)) x.type = GGML_TYPE_Q8_0;
            return with_model(some, DeviceWeights::widened_gb) * 1e3 / 16 * 32;
        };
    auto same = [](double a, double b) {
        return std::abs(a - b) < 1e-6;
    };
    CHECK(same(widened("attn_k.weight"),
               10 * 2048 * (8192 + 512) / 1e6));                 // queries and values follow the keys in all 10 layers
    CHECK(same(widened("attn_qkv_gate"), 30 * 2048 * 64 / 1e6)); // the small matrix follows the large one in all 30,
    CHECK(widened("ssm_beta_alpha") == 0);                       // but not the large one the small one
}

TEST(a_weight_of_the_wrong_size_or_format_is_named) {
    const Weights good = whole();
    auto with = [&](const char* name, const Weight& x) {
        Weights w = good;
        w[name] = x;
        const std::string s = problem_of(w);
        const bool named = has(s, name);
        if (!named) printf("  %s: \"%s\"\n", name, s.c_str());
        return named;
    };
    CHECK(with("blk.0.ssm_conv1d.weight", {GGML_TYPE_F32, {4, 4096}}));
    CHECK(with("blk.0.ssm_conv1d.weight", {GGML_TYPE_F32, {3, 8192}}));
    CHECK(with("blk.1.ple_conv1d.weight", {GGML_TYPE_F16, {4, 4096}}));
    CHECK(with("blk.38.ssm_a", {GGML_TYPE_F32, {16}}));
    CHECK(with("blk.5.hc_ffn_down_inject.weight", {GGML_TYPE_Q8_0, {8192, 512}}));
    CHECK(with("blk.39.ffn_gate_exps.weight", {GGML_TYPE_Q4_K, {2048, 512, 128}}));
    CHECK(with(TABLE.c_str(), {GGML_TYPE_IQ4_NL, {128, 160000000}}));
    CHECK(with("blk.3.attn_q.weight", {GGML_TYPE_I32, {2048, 8192}}));
    CHECK(with("blk.2.ffn_up_exps.weight", {GGML_TYPE_F8_E4M3, {2048, 512, 256}}));
    Weights w = good;
    w.erase("blk.21.ffn_gate_inp.weight");
    CHECK(has(problem_of(w), "it has no blk.21.ffn_gate_inp.weight"));
    CHECK(has(problem_of(good, {}, N_VOCAB - 1), "vocabulary"));
}

TEST(a_model_file_that_is_cut_off_is_refused) {
    const Weights w = whole();
    const std::string first = problem_of(w, {1, 0}), second = problem_of(w, {0, 1}), most = problem_of(w, {1 << 30, 0});
    CHECK(has(first, "part 1 is not complete") && has(first, "token_embd.weight"));
    CHECK(has(second, "part 2 is not complete") && has(second, TABLE));
    CHECK(has(most, "part 1 is not complete"));
}

TEST(a_draft_model_that_is_cut_off_or_in_another_format_is_refused) {
    const Weight features = {GGML_TYPE_Q4_K, {5 * 2048, 2048}}, more = {GGML_TYPE_F32, {256}};
    CHECK(has(draft_problem({{"fc.weight", features}}), "it has no enc.output_norm.weight")); // so this one is fine
    // nobody needs the last weight, but all of them are read when the drafter starts
    CHECK(has(draft_problem({{"fc.weight", features}, {"more.weight", more}}, 1), "more.weight is cut off"));
    // there are kernels for these, but they want the inputs in another form
    for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_BF16, GGML_TYPE_F32})
        CHECK(has(draft_problem({{"fc.weight", {type, {5 * 2048, 2048}}}}), "fc.weight in "));
}

// One row of a batch that ends too early makes all of them zeros, and whoever wanted them can see it.
TEST(rows_that_are_missing_are_noticed) {
    constexpr int ROWS = 1000;
    std::vector<float> table(ROWS * NGRAM_WIDTH);
    for (size_t i = 0; i < table.size(); ++i) table[i] = float(i + 1);
    const size_t row = NGRAM_WIDTH * sizeof(float), size = ROWS * row - 100;
    const TempFile file;
    FILE* const f = _wfopen(file.path.c_str(), L"wb");
    CHECK(f && fwrite(table.data(), 1, size, f) == size);
    if (f) fclose(f);

    const auto m = std::make_unique<Model>();
    const auto pieces = std::make_shared<FilePieces>();
    CHECK(pieces->open(file.name()));
    m->files.push_back({nullptr, (const uint8_t*) table.data(), file.name(), nullptr, size, pieces});
    m->ngram.p = m->files[0].base;
    m->ngram.type = GGML_TYPE_F32;
    m->ngram.rb = row;
    std::vector<float> got(3 * NGRAM_WIDTH);
    auto read = [&](std::initializer_list<int64_t> rows) {
        std::fill(got.begin(), got.end(), -1.f);
        m->ngram_read(rows.begin(), rows.size(), (uint8_t*) got.data());
        return !m->rows_missing.exchange(false);
    };
    auto right = [&](std::initializer_list<int64_t> rows) {
        size_t at = 0;
        for (const int64_t r : rows) {
            if (memcmp(&got[at], &table[size_t(r) * NGRAM_WIDTH], row)) return false;
            at += NGRAM_WIDTH;
        }
        return true;
    };
    CHECK(read({5, 998, 0}) && right({5, 998, 0}));
    pieces->to_fail = 2; // the SSD stumbles
    CHECK(read({5, 998, 0}) && right({5, 998, 0}));
    CHECK(!read({5, 999, 0}) && got == std::vector<float>(got.size())); // the last row is not all there
    pieces->to_fail = INT_MAX;
    CHECK(!read({5, 998, 0}) && got == std::vector<float>(got.size()));
    pieces->to_fail = 0;
    CHECK(read({5, 998, 0}) && right({5, 998, 0}));
}

namespace {

// Writes one number after the other. In one of its passes rows are missing.
struct Counter : Writer {
    const Model& M;
    int last = 0, passes = 0, bad_pass = 0;
    std::vector<int> kept; // tokens per pass

    explicit Counter(const Model& M) : Writer("test"), M(M) {}

    bool begin(Engine&) override { return true; }

    bool pass(Engine& e, const int* tokens, int rows) override {
        e.passed(tokens, rows);
        last = tokens[0];
        if (++passes == bad_pass) M.rows_missing = true;
        return true;
    }

    const float* scores(int) const override { return nullptr; }

    int best(int) const override { return last + 1; }

    void commit(Engine& e, int k) override {
        kept.push_back(k);
        e.accepted(k);
    }

    bool end(Engine&) override { return true; }

    int most() const override { return 1; }
};

} // namespace

// The answer ends before the pass whose rows are missing, and the engine knows only what came before it.
TEST(an_answer_ends_where_rows_are_missing) {
    const auto m = std::make_unique<Model>();
    const auto e = std::make_unique<Engine>(*m, 256, std::vector<int>{6}, 1, true, 0);
    Counter w(*m);
    e->writer = &w;
    w.bad_pass = 4;
    const GenerateOptions o = {.copy = GenerateOptions::NEVER};
    const Generated broken = generate(*e, nullptr, 1, 10, o);
    const std::vector<int> three = {1, 2, 3}, six = {1, 2, 3, 4, 5, 6};
    CHECK(broken.failed && broken.ids == three);
    CHECK(e->history == three && e->n == 3);
    CHECK(w.kept == std::vector<int>({1, 1, 1, 0}));
    const Generated next = generate(*e, nullptr, 4, 3, o); // only that answer
    CHECK(!next.failed && next.ids.size() == 3 && e->history == six);
}
