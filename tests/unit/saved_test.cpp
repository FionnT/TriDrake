// Conversations on the SSD (run/saved.h), with an engine that never computes: its state is made up here
#include "base/wide.h"
#include "run/saved.h"
#include "test.h"
#include <cstring>
#include <filesystem>
#include <memory>
#include <thread>

using namespace tridrake;

namespace {

std::string temporary(const char* name) {
    return utf8((std::filesystem::temp_directory_path() / name).c_str());
}

// A model file with a large and a small tensor: always the same names, types and shapes, with other weights
struct Weights {
    std::string path;
    Model m;

    Weights(const char* name, float large, float little) : path(temporary(name)) {
        ggml_context* const c = ggml_init({2 << 20, nullptr, false});
        gguf_context* const g = gguf_init_empty();
        auto add = [&](const char* title, int rows, float first) {
            ggml_tensor* const t = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, rows);
            ggml_set_name(t, title);
            for (int i = 0; i < 64 * rows; ++i) ((float*) t->data)[i] = first + float(i);
            gguf_add_tensor(g, t);
        };
        add("blk.0.large.weight", 4096, large);
        add("blk.0.little.weight", 1, little);
        CHECK(gguf_write_to_file(g, path.c_str(), false));
        gguf_free(g);
        ggml_free(c);

        // like Model::open, but without a mapping, which would stay until the program ends
        ggml_context* shapes = nullptr;
        gguf_context* const file = gguf_init_from_file(path.c_str(), {true, &shapes});
        auto pieces = std::make_shared<FilePieces>();
        CHECK(file && pieces->open(path));
        m.files.push_back({file, nullptr, path, shapes, 0, std::move(pieces)});
        for (int64_t i = 0; i < gguf_get_n_tensors(file); ++i) m.where[gguf_get_tensor_name(file, i)] = {0, i};
    }

    ~Weights() {
        for (const Model::File& f : m.files) {
            gguf_free(f.g);
            ggml_free(f.shapes);
        }
        m.files.clear();
        std::error_code ignored;
        std::filesystem::remove(wide(path), ignored);
    }
};

// An engine binds the thread that makes it to a core, so it gets a thread of its own
template <class F> void with_engine(Model& m, int context, F&& f) {
    std::thread([&] { f(*std::make_unique<Engine>(m, context, std::vector<int>{0}, 1, true, 0)); }).join();
}

std::vector<int> words(int n, int from) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(from + i);
    return v;
}

// a conversation, with a state that only `mark` has
void put(Engine& e, const std::vector<int>& tokens, uint8_t mark) {
    const size_t bytes = tokens.size() * KvCache::ROW_BYTES;
    for (int a = 0; a < N_SPARSE; ++a) {
        memset(e.cache.key(a, 0, 0), mark + a, bytes);
        memset(e.cache.value(a, 0, 0), mark + a + 100, bytes);
        e.index_pool[size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM] = f16(mark);
    }
    for (Buffer<float>* b : {&e.delta_state, &e.conv_ring, &e.ngram_ring, &e.index_raw})
        (*b)[0] = (*b)[b->n - 1] = mark;
    e.taken(tokens.data(), (int) tokens.size());
}

bool has_state(Engine& e, int n, uint8_t mark) {
    bool good = e.n == n && (int) e.history.size() == n;
    for (int a = 0; a < N_SPARSE; ++a) {
        good &= *e.cache.key(a, 0, 0) == uint8_t(mark + a) && *e.cache.key(a, 1, n - 1) == uint8_t(mark + a);
        good &= *e.cache.value(a, 0, 0) == uint8_t(mark + a + 100) &&
                *e.cache.value(a, 1, n - 1) == uint8_t(mark + a + 100);
        good &= e.index_pool[size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM] == f16(mark);
    }
    for (Buffer<float>* b : {&e.delta_state, &e.conv_ring, &e.ngram_ring, &e.index_raw})
        good &= (*b)[0] == mark && (*b)[b->n - 1] == mark;
    return good;
}

// Another program keeps this byte of the file for itself, so that reading it fails as on a bad disk
struct Locked {
    HANDLE h;

    Locked(const std::string& path, uint64_t at)
        : h(CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr)) {
        CHECK(LockFile(h, DWORD(at), DWORD(at >> 32), 1, 0));
    }

    ~Locked() { CloseHandle(h); }
};

// writes one number into the file and returns the one that was there
int32_t patch(const std::string& path, int at, int32_t value) {
    const HANDLE h =
        CreateFileW(wide(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    int32_t old = 0;
    DWORD n = 0;
    SetFilePointer(h, at, nullptr, FILE_BEGIN);
    CHECK(ReadFile(h, &old, sizeof old, &n, nullptr) && n == sizeof old);
    SetFilePointer(h, at, nullptr, FILE_BEGIN);
    CHECK(WriteFile(h, &value, sizeof value, &n, nullptr) && n == sizeof value);
    CloseHandle(h);
    return old;
}

} // namespace

TEST(weights_of_the_same_shape_are_told_apart) {
    Weights a("tridrake-a.gguf", 0, 0), copy("tridrake-copy.gguf", 0, 0), large("tridrake-large.gguf", 1, 0),
        little("tridrake-little.gguf", 0, 1);
    const uint64_t it = fingerprint(a.m);
    CHECK(it && it == fingerprint(a.m) && it == fingerprint(copy.m)); // whatever the file is called
    CHECK(it != fingerprint(large.m) && it != fingerprint(little.m));
    copy.m.vocab = {"a", "b"}; // the same weights with other words
    CHECK(it != fingerprint(copy.m));
}

TEST(a_saved_conversation_comes_back_in_another_run) {
    Weights here("tridrake-here.gguf", 0, 0), there("tridrake-there.gguf", 0, 0);
    const std::string path = temporary("tridrake-test.tridrake");
    const Picture seen = here.m.pictures.add("a picture", 3, 2, {});
    there.m.pictures.add("another picture", 5, 5, {}); // so the first one gets another number there
    std::vector<int> text = words(300, 1000);
    for (int i = 0; i < seen.pieces(); ++i) text[100 + i] = seen.first + i;
    with_engine(here.m, 1024, [&](Engine& e) {
        CHECK(!save_conversation(path, e, nullptr).empty()); // nothing there yet
        put(e, text, 7);
        CHECK(save_conversation(path, e, nullptr).empty());
        CHECK(e.history == text && has_state(e, 300, 7));
    });
    with_engine(there.m, 512, [&](Engine& e) {
        CHECK(load_conversation(path, e, nullptr).empty());
        CHECK(has_state(e, 300, 7) && e.wrote_from == 0);
        const Picture now = there.m.pictures.of(e.history.at(100));
        CHECK(now.key == "a picture" && now.first != seen.first);
        for (int i = 0; i < 300; ++i) CHECK(e.history[i] == (i < 100 || i >= 106 ? text[i] : now.first + i - 100));
    });
    with_engine(there.m, 256, [&](Engine& e) {
        CHECK(load_conversation(path, e, nullptr).find("there is room for 256") != std::string::npos);
        CHECK(e.n == 0);
    });
    std::filesystem::remove(wide(path));
}

TEST(a_file_that_cannot_be_loaded_leaves_the_conversation_alone) {
    constexpr int FORMAT_AT = 8, TOKENS_AT = 12, TEXT_AT = 48; // in the file
    Weights mine("tridrake-mine.gguf", 0, 0), other("tridrake-other.gguf", 1, 0);
    const std::string path = temporary("tridrake-test.tridrake");
    with_engine(mine.m, 1024, [&](Engine& e) {
        put(e, words(300, 1000), 7);
        CHECK(save_conversation(path, e, nullptr).empty());
        const std::vector<int> now = words(50, 5000);
        put(e, now, 9);
        auto refused = [&](const std::string& file, const char* why) {
            const std::string s = load_conversation(file, e, nullptr);
            CHECK(s.find(why) != std::string::npos);
            CHECK(e.history == now && has_state(e, 50, 9));
        };
        refused(path + ".none", "cannot open");
        refused(mine.path, "not a saved conversation");
        std::swap(mine.m.files, other.m.files);
        refused(path, "another model");
        std::swap(mine.m.files, other.m.files);

        struct {
            int at, value;
            const char* why;
        } const wrong[] = {
            {FORMAT_AT, 1, "older version"}, {FORMAT_AT, 99, "newer version"},
            {TOKENS_AT, -1, "incomplete"},   {TOKENS_AT, 299, "incomplete"},
            {TEXT_AT, N_VOCAB, "damaged"},   {TEXT_AT, FIRST_PIECE, "damaged"}}; // of a picture that is not in the list

        for (const auto& w : wrong) {
            const int32_t old = patch(path, w.at, w.value);
            refused(path, w.why);
            patch(path, w.at, old);
        }
        const uint64_t size = std::filesystem::file_size(wide(path));
        {
            const Locked first(path, TEXT_AT);
            refused(path, "failed");
        }
        std::filesystem::resize_file(wide(path), size - 1);
        refused(path, "incomplete");
        std::filesystem::resize_file(wide(path), size);
        {
            // only this is found out too late
            const Locked last(path, size - 1);
            CHECK(load_conversation(path, e, nullptr).find("is empty now") != std::string::npos);
            CHECK(e.n == 0 && e.history.empty());
        }
        put(e, now, 9);
        CHECK(load_conversation(path, e, nullptr).empty() && e.history == words(300, 1000));
    });
    std::filesystem::remove(wide(path));
}
