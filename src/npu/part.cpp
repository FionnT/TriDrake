#include "npu/part.h"
#include "base/options.h"
#include "npu/borrow.h"
#include "npu/device.h"
#define NOMINMAX
#include <windows.h>

namespace tridrake {

Device NpuPart::find() {
    npu_settings();
    // Before the library is loaded, so that its rpcmem_alloc2 is ours: the GPU's layers are lent to the NPU, and a slot may be lent too
    // (accel/stream_reader.h). Until this ran, npu_around() could only say that the library was in use already.
    const bool borrows = npu_borrows();
    if (owner && !borrows) {
        problem = "its library cannot use the GPU's memory";
        return {};
    }
    return npu_device();
}

int NpuPart::fresh_rows(int rows) {
    if (gpu_attention) return 0;
    return env_int("TRIDRAKE_OUTSIDE", rows > IN_WINDOW) ? NpuGraph::MAX_TOKENS : 0;
}

std::unique_ptr<LayerGraph> NpuPart::make_graph() {
    // here and not with the first batch: the engine is handed the cache right after open(), before the first batch
    if (gpu_attention && !gpu)
        if (const char* s = open_gpu()) gpu_error = s;
    return make_npu_graph(NpuGraph::MAX_TOKENS);
}

const char* NpuPart::open_gpu() {
    if (gpu) return nullptr;
    auto made = std::make_unique<GpuAttn>();
    // Q4_0 keys and values when Q8_0 would not fit in what is free: the cache is in ordinary memory too
    const size_t q8 = size_t(state.rows) * 2 * N_SPARSE * ggml_row_size(GGML_TYPE_Q8_0, N_KV_HEAD * HEAD_DIM);
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    const bool tight = gpu_attn_q4 || q8 + (size_t(3) << 30) > mem.ullAvailPhys; // keep 3 GiB free
    if (const char* s = made->open(*model, state.rows, state.most, tight ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0)) return s;
    gpu = std::move(made);
    // The cache lies in the GPU's memory, which the CPU sees too: the reader's state points at those tensors, so the
    // writer and hand_over() find keys, values and index where they expect them (accel/graph_reader.cpp).
    DeviceState& held = gpu->cache_state();
    for (int a = 0; a < N_SPARSE; ++a) {
        state.keys[a] = held.keys[a];
        state.values[a] = held.values[a];
        state.index[a] = held.index[a];
        state.index_raw[a] = held.index_raw[a];
    }
    return nullptr;
}

bool NpuPart::before_close() {
    gpu.reset();
    return true;
}

std::unique_ptr<LayerGraph> NpuPart::make_npu_graph(int max_tokens) {
    auto made = std::make_unique<NpuGraph>(backend, weights, state, max_tokens);
    npu = made.get();
    npu->gather_from = env_int("TRIDRAKE_GATHER", npu->gather_from);
    if (gpu) npu->gpu = gpu.get();
    return made;
}

// the largest working memory once, checked before the NPU gets any work
const char* NpuPart::take_working_memory() {
    if (!gpu_error.empty()) return gpu_error.c_str();
    Session::Use use(*session);
    size_t working = 0;
    if (const char* s = measure(working)) return s;
    buffers = state.bytes + working + beside(); // the slots are weights: they are mapped outside this window, like the resident ones
    if (buffers > NPU_WINDOW) return "the context is too long for the NPU's address window";
    return npu->reserve();
}

// One slot for each kind of layer in [from, to): a DeltaNet layer's weights cannot lie in a sparse layer's tensors. Every layer of the range
// then knows its slot, and the slots are filled with the first layer of their kind, so that the graph can be built for them at once.
const char* NpuPart::make_slots(Model& M, int from, int to, int most) {
    Session::Use use(*session);
    slot_for.assign(N_LAYER, -1);
    constexpr int TURNS = 2;
    std::vector<int> kind_first, kind_turn; // the kind's first slot, and which of them the next layer gets
    for (int l = from; l < to; ++l) {
        int kind = -1;
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i].kind >= 0 && DeviceWeights::same_kind(M, slots[i].source, l)) kind = slots[i].kind;
        if (kind < 0) {
            kind = int(kind_first.size());
            for (int k = 0; k < TURNS; ++k) {
                if (int(slots.size()) >= most) return "too many kinds of layers for the memory that is left";
                const int index = N_LAYER + int(slots.size());
                if (const char* s = weights.slot(M, device, l, index)) return s;
                slots.push_back({index, l, kind});
            }
            kind_first.push_back(int(slots.size()) - TURNS);
            kind_turn.push_back(0);
        }
        const int first = kind_first[size_t(kind)];
        const int turn = kind_turn[size_t(kind)]++ % TURNS;
        const int found = first + turn;
        slot_for[l] = found;
        if (getenv("TRIDRAKE_TRACE"))
            fprintf(stderr, "  slot %d (layer %d) for layer %d\n", slots[size_t(found)].index, slots[size_t(found)].source, l);
    }
    for (const Slot& s : slots) slot_bytes += size_t(weights.gib(s.index) * 1073741824.);
    return nullptr;
}

const char* NpuPart::stream_copy(int layer) {
    const int at = slot_for[layer];
    if (at < 0) return "that layer is not streamed";
    Slot& s = slots[size_t(at)];
    if (s.source == layer) return nullptr;
    const auto image = images.find(layer);
    if (image == images.end()) return "no image of that layer";
    if (const char* e = weights.refill_image(s.index, image->second)) return e;
    s.source = layer;
    return nullptr;
}

int NpuPart::slot_of(int layer) const {
    if (layer < 0 || layer >= N_LAYER) return -1;
    const int at = slot_for[layer];
    return at < 0 ? -1 : slots[size_t(at)].index; // the layer number the slot's tensors are named after
}

const char* NpuPart::stream(int layer) {
    if (layer < 0 || layer >= N_LAYER) return "no such layer";
    const int at = slot_for[layer];
    if (at < 0) return "that layer is not streamed";
    Slot& s = slots[size_t(at)];
    if (s.source == layer) return nullptr; // its weights are there already
    if (getenv("TRIDRAKE_NO_REFILL")) return nullptr; // for measuring: the slot keeps what it has
    Session::Use use(*session);
    // The device must be done with the weights in that memory: a graph that has returned may still be reading them.
    if (backend) ggml_backend_synchronize(backend);
    const auto image = images.find(layer);
    if (image != images.end()) {
        if (const char* e = weights.refill_image(s.index, image->second)) return e;
    } else if (const char* e = weights.refill(*model, device, layer, s.index)) {
        return e;
    }
    if (getenv("TRIDRAKE_TRACE")) fprintf(stderr, "  refilled slot %d from layer %d\n", s.index, layer);
    s.source = layer;
    return nullptr;
}

// One image for each streamed layer, taken from its slot just after the library has read that layer: the weights as it left them, tiled.
// A refill then costs a copy of 0.49 GiB instead of packing the layer out of the file again, which takes four times as long. The CPU writes
// with these images too, so they cost no more RAM than the tiles they replace (accel/stream_reader.cpp, share_images).
const char* NpuPart::keep_image(int layer) {
    const int at = slot_for[layer];
    if (at < 0) return nullptr;
    const Slot& s = slots[size_t(at)];
    if (s.source != layer) return nullptr;
    if (images.count(layer)) return nullptr; // taken on the batch in which the library read that layer, and it has not changed since
    if (const char* e = weights.slot_image(s.index, images[layer])) return e;
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(stderr, "  image of layer %d: %.3f GiB\n", layer, double(images[layer].size()) / 1073741824.);
    return nullptr;
}

const char* NpuPart::after_first_batch() {
    return session->start(device.dev, atof(env("TRIDRAKE_PULSE", "2").c_str()));
}

} // namespace tridrake
