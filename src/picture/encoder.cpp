#include "picture/encoder.h"
#include "accel/room.h"
#include "base/clock.h"
#include "base/windows.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "model/spec.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>

namespace tridrake {
namespace {

constexpr int MAX_NODES = 2048;
constexpr int GPU_HEAD = 80; // the next size of heads for which the GPU library has attention

struct Closer {
    void operator()(gguf_context* g) const { gguf_free(g); }

    void operator()(ggml_context* c) const { ggml_free(c); }

    void operator()(FILE* f) const { fclose(f); }
};

template <class T> using Owned = std::unique_ptr<T, Closer>;

// The engine ties the thread that calls it to one core, and the threads of ggml's CPU library may take that over from it: then twelve of them
// share this core, and a picture takes ten times as long. While this exists, the calling thread may run anywhere.
class AllCores {
public:
    explicit AllCores(bool yes) {
        DWORD_PTR all, system;
        if (yes && GetProcessAffinityMask(GetCurrentProcess(), &all, &system))
            before = SetThreadAffinityMask(GetCurrentThread(), all);
    }

    ~AllCores() {
        if (before) SetThreadAffinityMask(GetCurrentThread(), before);
    }

    AllCores(const AllCores&) = delete;
    AllCores& operator=(const AllCores&) = delete;

private:
    DWORD_PTR before = 0;
};

// what the file says about the network
struct Head {
    int layers = 0, width = 0, heads = 0;
    float eps = 1e-6f;
    std::string problem;

    Head(const gguf_context* g, const std::string& file, int patch) {
        if (!g) {
            problem = "cannot read " + file;
            return;
        }
        auto number = [&](const char* key, int otherwise) {
            const int64_t k = gguf_find_key(g, key);
            return k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_UINT32 ? (int) gguf_get_val_u32(g, k) : otherwise;
        };
        const int64_t kind = gguf_find_key(g, "clip.projector_type"),
                      small = gguf_find_key(g, "clip.vision.attention.layer_norm_epsilon");
        layers = number("clip.vision.block_count", 0);
        width = number("clip.vision.embedding_length", 0);
        heads = number("clip.vision.attention.head_count", 0);
        if (small >= 0 && gguf_get_kv_type(g, small) == GGUF_TYPE_FLOAT32) eps = gguf_get_val_f32(g, small);
        if (kind < 0 || gguf_get_kv_type(g, kind) != GGUF_TYPE_STRING ||
            strcmp(gguf_get_val_str(g, kind), "qwen3vl_merger") || layers < 1 || width < 1 || heads < 1 ||
            number("clip.vision.patch_size", 0) != patch || number("clip.vision.spatial_merge_size", 2) != 2 ||
            number("clip.vision.projection_dim", 0) != N_EMBD)
            problem = file + " is not the picture encoder of Qwen4-35B-A3B";
    }
};

} // namespace

std::string PictureEncoder::check(const std::string& file) {
    const Owned<gguf_context> g(gguf_init_from_file(file.c_str(), {true, nullptr}));
    return Head(g.get(), file, PATCH).problem;
}

std::string PictureEncoder::open(const std::string& file, const Device& device, Session* library) {
    close();
    ggml_context* shapes = nullptr;
    const Owned<gguf_context> g(gguf_init_from_file(file.c_str(), {true, &shapes}));
    const Owned<ggml_context> owned_shapes(shapes);
    const Owned<FILE> f(fopen(file.c_str(), "rb"));
    const Head head(g.get(), file, PATCH);
    if (!head.problem.empty()) return head.problem;
    if (!f) return "cannot read " + file;
    layers = head.layers;
    width = head.width;
    heads = head.heads;
    eps = head.eps;

    std::vector<uint8_t> data;
    auto read = [&](const ggml_tensor* t) {
        data.resize(ggml_nbytes(t));
        const int64_t i = gguf_find_tensor(g.get(), t->name);
        return !_fseeki64(f.get(), int64_t(gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), i)),
                          SEEK_SET) &&
               fread(data.data(), 1, data.size(), f.get()) == data.size();
    };
    auto floats = [&](const char* name, std::vector<float>& v) {
        const ggml_tensor* t = ggml_get_tensor(shapes, name);
        if (!t || !read(t)) return false;
        v.resize(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32)
            memcpy(v.data(), data.data(), data.size());
        else if (const auto convert = ggml_get_type_traits(t->type)->to_float)
            convert(data.data(), v.data(), (int64_t) v.size());
        else
            return false;
        return true;
    };
    // The two convolutions are for two frames of a video. For a picture both get the same, so one product with their sum does it.
    std::vector<float> first, second;
    if (!floats("v.patch_embd.weight", first) || !floats("v.patch_embd.weight.1", second) ||
        !floats("v.position_embd.weight", places) || first.size() != size_t(PATCH_VALUES) * width ||
        second.size() != first.size())
        return file + " is incomplete";
    for (size_t i = 0; i < first.size(); ++i) first[i] += second[i];
    side = (int) std::lround(std::sqrt(double(places.size()) / width));

    const AllCores cores(!device.dev);
    std::optional<Session::Use> use;
    if (library) use.emplace(*library);
    lock = library;
    backend = device.dev ? ggml_backend_dev_init(device.dev, nullptr) : ggml_backend_cpu_init();
    if (!backend) return "no backend for the picture encoder";
    cpu = !device.dev;
    floor = must_stay_free(device);
    if (cpu) ggml_backend_cpu_set_n_threads(backend, 12);
    weights = ggml_init({ggml_tensor_overhead() * 512, nullptr, true});
    for (ggml_tensor* t = ggml_get_first_tensor(shapes); t; t = ggml_get_next_tensor(shapes, t)) {
        const std::string name = t->name;
        if (name == "v.position_embd.weight" || name == "v.patch_embd.weight.1") continue;
        ggml_tensor* const x =
            name == "v.patch_embd.weight"
                ? ggml_new_tensor_2d(weights, GGML_TYPE_F32, PATCH_VALUES, width)
                : ggml_new_tensor(weights, t->type == GGML_TYPE_BF16 ? GGML_TYPE_F16 : t->type, ggml_n_dims(t), t->ne);
        ggml_set_name(x, t->name);
        by_name[name] = x;
    }
    memory = ggml_backend_alloc_ctx_tensors(weights, backend);
    if (!memory) {
        close();
        return "no memory for the picture encoder";
    }
    ggml_backend_buffer_set_usage(memory, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    bytes = ggml_backend_buffer_get_size(memory);
    for (auto& [name, x] : by_name) {
        if (name == "v.patch_embd.weight") {
            ggml_backend_tensor_set(x, first.data(), 0, ggml_nbytes(x));
            continue;
        }
        const ggml_tensor* t = ggml_get_tensor(shapes, name.c_str());
        if (!read(t)) {
            close();
            return file + " is incomplete";
        }
        if (t->type == GGML_TYPE_BF16) {
            std::vector<float> v(ggml_nelements(t));
            ggml_bf16_to_fp32_row((const ggml_bf16_t*) data.data(), v.data(), (int64_t) v.size());
            ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t*) data.data(), (int64_t) v.size());
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    }
    return "";
}

void PictureEncoder::close() {
    std::optional<Session::Use> use;
    if (lock) use.emplace(*lock);
    if (c) ggml_free(c);
    if (memory) ggml_backend_buffer_free(memory);
    if (weights) ggml_free(weights);
    if (backend) ggml_backend_free(backend);
    c = weights = nullptr;
    memory = nullptr;
    backend = nullptr;
    by_name.clear();
    missing.clear();
}

ggml_tensor* PictureEncoder::weight(const std::string& name) {
    const auto it = by_name.find(name);
    if (it != by_name.end()) return it->second;
    missing = name;
    return by_name.begin()->second;
}

ggml_tensor* PictureEncoder::linear(const std::string& name, ggml_tensor* x) {
    return ggml_add(c, ggml_mul_mat(c, weight(name + ".weight"), x), weight(name + ".bias"));
}

ggml_tensor* PictureEncoder::norm(const std::string& name, ggml_tensor* x) {
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), weight(name + ".weight")), weight(name + ".bias"));
}

// q, k, v: [dim][patches][heads]. Returns [width][patches]
ggml_tensor* PictureEncoder::attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
    const int64_t dim = q->ne[0], n = q->ne[1];
    auto attend = [&](ggml_tensor* a, ggml_tensor* b, ggml_tensor* d) {
        ggml_tensor* const y = ggml_flash_attn_ext(c, a, ggml_cast(c, b, GGML_TYPE_F16), ggml_cast(c, d, GGML_TYPE_F16),
                                                   nullptr, 1.f / std::sqrt((float) dim), 0, 0);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        return y;
    };
    ggml_tensor* const y = attend(q, k, v);
    if (dim >= GPU_HEAD || ggml_backend_supports_op(backend, y)) return ggml_reshape_2d(c, y, width, n);
    // zeros at the end of every row change nothing
    auto padded = [&](ggml_tensor* t) {
        return ggml_pad(c, ggml_cont(c, t), int(GPU_HEAD - dim), 0, 0, 0);
    };
    ggml_tensor* const z = attend(padded(q), padded(k), padded(v));
    return ggml_cont_2d(c, ggml_view_3d(c, z, dim, heads, n, z->nb[1], z->nb[2], 0), width, n);
}

ggml_tensor* PictureEncoder::layer(int l, ggml_tensor* x, ggml_tensor* positions) {
    const std::string at = "v.blk." + std::to_string(l) + ".";
    const int64_t n = x->ne[1], dim = width / heads;
    ggml_tensor* const qkv = linear(at + "attn_qkv", norm(at + "ln1", x));
    auto part = [&](int i) {
        return ggml_view_3d(c, qkv, dim, heads, n, ggml_row_size(qkv->type, dim), qkv->nb[1],
                            ggml_row_size(qkv->type, size_t(i) * width));
    };
    // the first half of a head turns with the row, the second with the column
    auto turned = [&](ggml_tensor* t) {
        int turns[4] = {int(dim / 4), int(dim / 4), int(dim / 4), int(dim / 4)};
        return ggml_rope_multi(c, t, positions, nullptr, int(dim / 2), turns, GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0,
                               1, 32, 1);
    };
    auto by_head = [&](ggml_tensor* t) {
        return ggml_permute(c, t, 0, 2, 1, 3);
    };
    ggml_tensor* const y = attention(by_head(turned(part(0))), by_head(turned(part(1))), by_head(part(2)));
    x = ggml_add(c, x, linear(at + "attn_out", y));
    return ggml_add(c, x, linear(at + "ffn_down", ggml_gelu(c, linear(at + "ffn_up", norm(at + "ln2", x)))));
}

std::string PictureEncoder::encode(const Image& picture, std::vector<float>& vectors) {
    const double t0 = now_ms();
    const int across = picture.w / PATCH, down = picture.h / PATCH, n = across * down;
    if (!backend) return "there is no picture encoder";
    if (n < JOINED || picture.w % PIECE_PIXELS || picture.h % PIECE_PIXELS) return "a picture of the wrong size";

    // The patches in the order in which four neighbours follow each other, because they are joined at the end.
    std::vector<float> pixels(size_t(n) * PATCH_VALUES), place(size_t(n) * width);
    std::vector<int> positions(size_t(n) * 4);
    // the grid of places, stretched over the picture so that the corners stay corners
    const float to_x = across > 1 ? float(side - 1) / (across - 1) : 0,
                to_y = down > 1 ? float(side - 1) / (down - 1) : 0;
    for (int i = 0; i < n; ++i) {
        const int piece = i / JOINED, x = piece % (across / 2) * 2 + i % 2, y = piece / (across / 2) * 2 + i % 4 / 2;
        positions[i] = positions[2 * n + i] = y;
        positions[n + i] = positions[3 * n + i] = x;
        float* const p = &pixels[size_t(i) * PATCH_VALUES];
        for (int color = 0; color < 3; ++color)
            for (int r = 0; r < PATCH; ++r) {
                const uint8_t* const from = &picture.rgb[(size_t(y * PATCH + r) * picture.w + x * PATCH) * 3 + color];
                for (int k = 0; k < PATCH; ++k)
                    p[(color * PATCH + r) * PATCH + k] = (from[k * 3] / 255.f - 0.5f) / 0.5f;
            }
        const float gx = x * to_x, gy = y * to_y;
        const int x0 = std::min((int) gx, side - 1), y0 = std::min((int) gy, side - 1);
        const int x1 = std::min(x0 + 1, side - 1), y1 = std::min(y0 + 1, side - 1);
        const float fx = gx - x0, fy = gy - y0;
        auto grid = [&](int a, int b) {
            return &places[(size_t(b) * side + a) * width];
        };
        const float *a = grid(x0, y0), *b = grid(x1, y0), *d = grid(x0, y1), *e = grid(x1, y1);
        float* const o = &place[size_t(i) * width];
        for (int k = 0; k < width; ++k)
            o[k] = (a[k] * (1 - fx) + b[k] * fx) * (1 - fy) + (d[k] * (1 - fx) + e[k] * fx) * fy;
    }

    const AllCores cores(cpu);
    std::optional<Session::Use> use;
    if (lock) use.emplace(*lock);
    if (c) ggml_free(c);
    c = ggml_init({ggml_tensor_overhead() * MAX_NODES + ggml_graph_overhead_custom(MAX_NODES, false), nullptr, true});
    auto input = [&](ggml_type type, int64_t a, int64_t b) {
        ggml_tensor* const t = ggml_new_tensor_2d(c, type, a, b);
        ggml_set_input(t);
        return t;
    };
    ggml_tensor* const in = input(GGML_TYPE_F32, PATCH_VALUES, n);
    ggml_tensor* const in_place = input(GGML_TYPE_F32, width, n);
    ggml_tensor* const in_positions = input(GGML_TYPE_I32, int64_t(n) * 4, 1);
    ggml_tensor* x = ggml_add(c, linear("v.patch_embd", in), in_place);
    for (int l = 0; l < layers; ++l) x = layer(l, x, in_positions);
    x = ggml_reshape_2d(c, norm("v.post_ln", x), int64_t(width) * JOINED, n / JOINED);
    x = linear("mm.2", ggml_gelu(c, linear("mm.0", x)));
    ggml_set_output(x);
    ggml_cgraph* const g = ggml_new_graph_custom(c, MAX_NODES, false);
    ggml_build_forward_expand(g, x);
    if (!missing.empty()) return "the picture encoder's file lacks " + missing;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i)
        if (const ggml_tensor* t = ggml_graph_node(g, i); !ggml_backend_supports_op(backend, t))
            return std::string("the library does not take this operator: ") + ggml_op_desc(t) + ", node " +
                   std::to_string(i);

    struct Work {
        ggml_gallocr_t a;

        ~Work() { ggml_gallocr_free(a); }
    } work{ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))};

    if (!ggml_gallocr_alloc_graph(work.a, g)) return "no memory to encode a picture";
    working = ggml_gallocr_get_buffer_size(work.a, 0);
    ggml_backend_tensor_set(in, pixels.data(), 0, ggml_nbytes(in));
    ggml_backend_tensor_set(in_place, place.data(), 0, ggml_nbytes(in_place));
    ggml_backend_tensor_set(in_positions, positions.data(), 0, ggml_nbytes(in_positions));
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) return "encoding a picture failed";
    vectors.resize(ggml_nelements(x));
    ggml_backend_tensor_get(x, vectors.data(), 0, ggml_nbytes(x));
    if (!cpu && graphics_room_is_gone(floor)) return NO_ROOM; // asked while the working memory still counts
    ms = now_ms() - t0;
    return "";
}

} // namespace tridrake
