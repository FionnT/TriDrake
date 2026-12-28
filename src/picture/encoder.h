// The network that turns a picture into vectors for the model: a vision transformer of 27 layers over squares of 16 x 16 pixels, whose results are
// joined four by four. It has a file of its own ("mmproj"). It runs on the CPU, the GPU or the NPU, through ggml.
#pragma once
#include "accel/device.h"
#include "accel/session.h"
#include "ggml-alloc.h"
#include "picture/image.h"
#include <map>
#include <string>
#include <vector>

namespace tridrake {

class PictureEncoder {
public:
    PictureEncoder() = default;

    ~PictureEncoder() { close(); }

    PictureEncoder(const PictureEncoder&) = delete;
    PictureEncoder& operator=(const PictureEncoder&) = delete;

    // whether this file is such an encoder. Returns an error text, or an empty string
    static std::string check(const std::string& file);

    // device.dev = nullptr: the CPU. lock: of the device's library. Returns an error text, or an empty string.
    std::string open(const std::string& file, const Device& device = {}, Session* lock = nullptr);
    void close();

    // The vectors of a picture whose sides are multiples of PIECE_PIXELS, [pieces][N_EMBD] row by row. Returns an error text, or an empty string.
    // On a device it fails with NO_ROOM if graphics memory ran short meanwhile, because the vectors may be wrong then.
    std::string encode(const Image& picture, std::vector<float>& vectors);

    static constexpr const char* NO_ROOM = "other programs use too much graphics memory";

    static double must_stay_free(const Device& d) { return d.silent ? 0.5 : 0.1; } // GiB, as in Part::trouble

    bool on_cpu() const { return backend && cpu; } // it is open there

    double ms = 0;                 // of the last picture
    size_t bytes = 0, working = 0; // of the weights, of the last picture's working memory

private:
    static constexpr int PATCH = 16, PATCH_VALUES = PATCH * PATCH * 3, JOINED = 4; // patches in a piece

    ggml_tensor* weight(const std::string& name);
    ggml_tensor* linear(const std::string& name, ggml_tensor* x);
    ggml_tensor* norm(const std::string& name, ggml_tensor* x);
    ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v);
    ggml_tensor* layer(int l, ggml_tensor* x, ggml_tensor* positions);

    int layers = 0, width = 0, heads = 0;
    float eps = 1e-6f;
    std::vector<float> places; // what is added for the place in the picture: a square grid of [side][side][width]
    int side = 0;

    ggml_backend_t backend = nullptr;
    bool cpu = false;
    double floor = 0; // GiB of graphics memory that must stay free
    Session* lock = nullptr;
    ggml_context *weights = nullptr, *c = nullptr;
    ggml_backend_buffer_t memory = nullptr;
    std::map<std::string, ggml_tensor*> by_name;
    std::string missing;
};

} // namespace tridrake
