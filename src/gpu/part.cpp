#include "gpu/part.h"
#include "base/options.h"
#include "gpu/device.h"
#include <cstdio>

namespace tridrake {

Device GpuPart::find() {
    Device d = gpu_device(problem);
    d.alike = writes;
    return d;
}

std::unique_ptr<LayerGraph> GpuPart::make_graph() {
    return std::make_unique<LayerGraph>(backend, weights, state, env_int("TRIDRAKE_GPU_BATCH", max_tokens));
}

const char* GpuPart::after_first_batch() {
    if (const char* s = session->start(device.dev, 0)) return s;
    if (!writes) return nullptr;
    auto made = std::make_unique<GpuSteps>(weights, state, cpu_prefix);
    if (const char* s = made->open(device.dev)) // then it only reads
        fprintf(stderr, "GPU: %s %s; the CPU writes\n", s, made->P.log.c_str());
    else
        writing = std::move(made);
    return nullptr;
}

} // namespace tridrake
