// How fast the NPU reads weights, through the operators of the signed library: half a gigabyte of matrices, each multiplied with a few tokens. No model.
#include "npu_jobs.h"
#include "accel/session.h"
#include "base/awake.h"
#include "base/options.h"
#include "ggml-alloc.h"
#include "npu/device.h"
#include <memory>

namespace tridrake::lab {

namespace {

constexpr int INPUTS = 2048, ROWS = 8192;

struct Matrices {
    ggml_context* tensors = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor*> all;
    size_t bytes = 0;

    ~Matrices() {
        if (buffer) ggml_backend_buffer_free(buffer);
        if (tensors) ggml_free(tensors);
    }
};

// tiled: in the layout that the library uses inside, so that it has nothing to convert
bool fill(Matrices& m, const Device& d, ggml_type type, bool tiled, size_t total) {
    const int count = int(total / ggml_row_size(type, INPUTS) / ROWS);
    m.tensors = ggml_init({ggml_tensor_overhead() * size_t(count + 1), nullptr, true});
    for (int i = 0; i < count; ++i) m.all.push_back(ggml_new_tensor_2d(m.tensors, type, INPUTS, ROWS));
    m.buffer = ggml_backend_alloc_ctx_tensors_from_buft(m.tensors, d.memory);
    if (!m.buffer) return false;
    ggml_backend_buffer_set_usage(m.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> small(ggml_nbytes(m.all[0]), 0x11); // small numbers in every format
    for (ggml_tensor* t : m.all) {
        if (tiled)
            d.tiled(t), memset(t->data, 0x11, ggml_nbytes(t));
        else
            ggml_backend_tensor_set(t, small.data(), 0, small.size());
        m.bytes += ggml_nbytes(t);
    }
    return true;
}

} // namespace

int npu_read() {
    npu_settings();
    const Device d = npu_device();
    if (!d.dev) {
        puts("no NPU");
        return 1;
    }
    ggml_log_set(Session::message, nullptr);
    const ggml_backend_t backend = ggml_backend_dev_init(d.dev, nullptr);
    if (!backend) return 1;
    int bad = 0;

    struct Kind {
        const char* name;
        ggml_type type;
        bool tiled;
    };

    for (const Kind& k : {Kind{"Q4_0 in tiles", GGML_TYPE_Q4_0, true}, Kind{"Q4_K in tiles", GGML_TYPE_Q4_K, true},
                          Kind{"Q8_0", GGML_TYPE_Q8_0, false}, Kind{"F16", GGML_TYPE_F16, false}}) {
        Matrices m;
        if (!fill(m, d, k.type, k.tiled, size_t(512) << 20)) {
            printf("  %s: no memory\n", k.name);
            ++bad;
            continue;
        }
        for (const int rows : {1, 2, 4, 8, 32, 128}) {
            ggml_context* c =
                ggml_init({ggml_tensor_overhead() * (m.all.size() + 4) + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, INPUTS, rows);
            ggml_cgraph* g = ggml_new_graph(c);
            for (ggml_tensor* w : m.all) ggml_build_forward_expand(g, ggml_mul_mat(c, w, x));
            const ggml_backend_buffer_t work = ggml_backend_alloc_ctx_tensors(c, backend);
            if (!work) return 1;
            const std::vector<float> ones(size_t(INPUTS) * rows, 0.01f);
            ggml_backend_tensor_set(x, ones.data(), 0, ones.size() * sizeof(float));
            double best[2] = {1e9, 1e9};
            for (int awake = 0; awake < 2; ++awake) {
                const auto helper = awake ? std::make_unique<Awake>() : nullptr;
                for (int i = 0; i < 6; ++i) {
                    const double t = now_ms();
                    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) return 1;
                    ggml_backend_synchronize(backend);
                    if (i) best[awake] = std::min(best[awake], now_ms() - t);
                }
            }
            printf("  %-14s %3d tokens at once: %6.1f GB/s, with an awake core %6.1f; %.2f ms per matrix of %.1f MB\n",
                   k.name, rows, m.bytes / best[0] / 1e6, m.bytes / best[1] / 1e6,
                   std::min(best[0], best[1]) / m.all.size(), m.bytes / 1e6 / m.all.size());
            ggml_backend_buffer_free(work);
            ggml_free(c);
        }
    }
    // the shortest way there and back: one tiny addition
    ggml_context* c = ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* x = ggml_new_tensor_1d(c, GGML_TYPE_F32, 1024);
    ggml_cgraph* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, ggml_add(c, x, x));
    const ggml_backend_buffer_t work = ggml_backend_alloc_ctx_tensors(c, backend);
    std::vector<double> ms;
    {
        const Awake awake;
        for (int i = 0; i < 500; ++i) {
            const double t = now_ms();
            ggml_backend_graph_compute(backend, g);
            ggml_backend_synchronize(backend);
            ms.push_back(now_ms() - t);
        }
    }
    std::sort(ms.begin(), ms.end());
    printf("  a tiny addition there and back: %.0f us, 95%% within %.0f\n", ms[ms.size() / 2] * 1e3,
           ms[ms.size() * 95 / 100] * 1e3);
    ggml_backend_buffer_free(work);
    ggml_free(c);
    ggml_backend_free(backend);
    return bad;
}

} // namespace tridrake::lab
