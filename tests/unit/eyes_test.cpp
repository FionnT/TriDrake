// Whose vectors of a picture are kept, if a device may have computed nonsense (picture/eyes.h). ggml's CPU device plays the GPU, with a tiny encoder.
#include "accel/room.h"
#include "base/windows.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "picture/eyes.h"
#include "test.h"
#include <cstring>
#include <filesystem>

using namespace tridrake;

namespace {

// an encoder of one layer and 64 values per patch, in a file that goes away again
struct TinyEncoder {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("tridrake-eyes-" + std::to_string(GetCurrentProcessId()) + ".gguf"))
            .string();

    TinyEncoder() {
        constexpr int WIDTH = 64, INNER = 96, PATCH = 16 * 16 * 3;
        gguf_context* const g = gguf_init_empty();
        gguf_set_val_str(g, "clip.projector_type", "qwen3vl_merger");
        for (auto [key, value] : {std::pair("clip.vision.block_count", 1),
                                  {"clip.vision.embedding_length", WIDTH},
                                  {"clip.vision.attention.head_count", 2},
                                  {"clip.vision.patch_size", 16},
                                  {"clip.vision.spatial_merge_size", 2},
                                  {"clip.vision.projection_dim", N_EMBD}})
            gguf_set_val_u32(g, key, uint32_t(value));
        ggml_context* const c = ggml_init({size_t(16) << 20, nullptr, false});
        auto add = [&](const std::string& name, int inputs, int rows = 1) {
            ggml_tensor* const t = ggml_new_tensor_2d(c, GGML_TYPE_F32, inputs, rows);
            ggml_set_name(t, name.c_str());
            for (int64_t i = 0; i < ggml_nelements(t); ++i)
                ((float*) t->data)[i] = 0.1f * std::sin(0.7f * i + name.size());
            gguf_add_tensor(g, t);
        };
        auto matrix = [&](const std::string& name, int inputs, int rows) {
            add(name + ".weight", inputs, rows);
            add(name + ".bias", rows);
        };
        auto norm = [&](const std::string& name) {
            add(name + ".weight", WIDTH);
            add(name + ".bias", WIDTH);
        };
        matrix("v.patch_embd", PATCH, WIDTH);
        add("v.patch_embd.weight.1", PATCH, WIDTH);
        add("v.position_embd.weight", WIDTH, 16);
        norm("v.blk.0.ln1");
        norm("v.blk.0.ln2");
        norm("v.post_ln");
        matrix("v.blk.0.attn_qkv", WIDTH, 3 * WIDTH);
        matrix("v.blk.0.attn_out", WIDTH, WIDTH);
        matrix("v.blk.0.ffn_up", WIDTH, INNER);
        matrix("v.blk.0.ffn_down", INNER, WIDTH);
        matrix("mm.0", 4 * WIDTH, INNER);
        matrix("mm.2", INNER, N_EMBD);
        gguf_write_to_file(g, path.c_str(), false);
        ggml_free(c);
        gguf_free(g);
    }

    ~TinyEncoder() {
        std::error_code e;
        std::filesystem::remove(path, e);
    }
};

// a BMP file of 64 x 64 pixels in one color
std::string picture(uint8_t color) {
    std::string s(54 + 64 * 64 * 3, char(color));
    memset(s.data(), 0, 54);
    auto put = [&](int at, uint32_t v) {
        memcpy(&s[size_t(at)], &v, 4);
    };
    s[0] = 'B';
    s[1] = 'M';
    put(2, uint32_t(s.size()));
    put(10, 54);
    put(14, 40);
    put(18, 64);
    put(22, 64);
    put(26, 1 | 24 << 16);
    return s;
}

// The processor that has encoded this picture. Its pieces are the whole text.
std::string who_encodes(Eyes& eyes, uint8_t color) {
    Eyes::Seen a;
    if (!eyes.look(picture(color), 64, a).empty()) return "no picture";
    std::vector<int> text;
    for (int i = 0; i < a.picture.pieces(); ++i) text.push_back(a.picture.first + i);
    eyes.encoded = 0;
    const std::string problem = eyes.see(text, 0);
    return !problem.empty() ? problem : eyes.encoded ? eyes.where : "nobody";
}

struct Shortage {
    explicit Shortage(double gib) { graphics_room_taken = gib; }

    ~Shortage() { graphics_room_taken = 0; }
};

constexpr double PLENTY = -1000, NOTHING = 1000; // whatever else uses graphics memory just now

} // namespace

TEST(a_device_that_adds_correctly_encodes_pictures) {
    const TinyEncoder file;
    Session lock;
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    CHECK(!lock.start(dev, 0));
    const Shortage none(PLENTY);
    Pictures all;
    bool there = true;
    Eyes eyes(all, file.path, [&] { return there ? Seat{{dev}, &lock, "device"} : Seat{}; });
    CHECK(eyes.check().empty());
    CHECK(who_encodes(eyes, 1) == "device");
    CHECK(who_encodes(eyes, 1) == "nobody"); // it is known
    there = false;                           // the reader has failed since then
    CHECK(who_encodes(eyes, 2) == "CPU");
}

TEST(vectors_from_a_device_that_computes_nonsense_are_not_kept) {
    const TinyEncoder file;
    Session lock; // it was never started, so it has no right answer to give
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    const Shortage none(PLENTY);
    Pictures all;
    int asked = 0;
    Eyes eyes(all, file.path, [&] {
        ++asked;
        return Seat{{dev}, &lock, "device"};
    });
    CHECK(who_encodes(eyes, 1) == "CPU");
    CHECK(who_encodes(eyes, 1) == "nobody"); // what is kept comes from the CPU
    CHECK(who_encodes(eyes, 2) == "CPU" && asked == 1);
    CHECK(eyes.will_take() == 0);
}

TEST(the_cpu_encodes_pictures_while_graphics_memory_is_short) {
    if (!graphics_room().limit) return; // a computer without a GPU
    const TinyEncoder file;
    Session lock;
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    CHECK(!lock.start(dev, 0));
    Pictures all;
    Eyes eyes(all, file.path, [&] { return Seat{{dev}, &lock, "device"}; });
    {
        const Shortage some(PLENTY);
        CHECK(who_encodes(eyes, 1) == "device");
    }
    {
        const Shortage all_gone(NOTHING);
        CHECK(who_encodes(eyes, 2) == "CPU");
    }
    const Shortage over(PLENTY);
    CHECK(who_encodes(eyes, 2) == "nobody");
    CHECK(who_encodes(eyes, 3) == "device");
}

TEST(an_encoder_says_when_memory_ran_short_while_it_worked) {
    if (!graphics_room().limit) return;
    const TinyEncoder file;
    Session lock;
    PictureEncoder encoder;
    const Image gray{64, 64, std::vector<uint8_t>(64 * 64 * 3, 93)};
    std::vector<float> vectors;
    const Shortage all_gone(NOTHING);
    CHECK(encoder.open(file.path, {ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0)}, &lock).empty());
    CHECK(encoder.encode(gray, vectors) == PictureEncoder::NO_ROOM);
    CHECK(encoder.open(file.path).empty() && encoder.encode(gray, vectors).empty()); // the CPU itself does not care
    CHECK(vectors.size() == size_t(4) * N_EMBD);
}
