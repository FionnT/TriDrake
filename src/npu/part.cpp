#include "npu/part.h"
#include "base/options.h"
#include "npu/borrow.h"
#include "npu/device.h"

namespace tridrake {

Device NpuPart::find() {
    npu_settings();
    if (owner && !npu_borrows()) {
        problem = "its library cannot use the GPU's memory";
        return {};
    }
    return npu_device();
}

int NpuPart::fresh_rows(int rows) {
    return env_int("TRIDRAKE_OUTSIDE", rows > IN_WINDOW) ? NpuGraph::MAX_TOKENS : 0;
}

std::unique_ptr<LayerGraph> NpuPart::make_graph() {
    return make_npu_graph(NpuGraph::MAX_TOKENS);
}

std::unique_ptr<LayerGraph> NpuPart::make_npu_graph(int max_tokens) {
    auto made = std::make_unique<NpuGraph>(backend, weights, state, max_tokens);
    npu = made.get();
    npu->gather_from = env_int("TRIDRAKE_GATHER", npu->gather_from);
    return made;
}

// the largest working memory once, checked before the NPU gets any work
const char* NpuPart::take_working_memory() {
    Session::Use use(*session);
    size_t working = 0;
    if (const char* s = measure(working)) return s;
    buffers = state.bytes + working + beside();
    if (buffers > NPU_WINDOW) return "the context is too long for the NPU's address window";
    return npu->reserve();
}

const char* NpuPart::after_first_batch() {
    return session->start(device.dev, atof(env("TRIDRAKE_PULSE", "2").c_str()));
}

} // namespace tridrake
