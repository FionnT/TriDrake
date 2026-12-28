#include "gpu/device.h"
#include "base/windows.h"
#include <cstdlib>
#include <utility>

namespace tridrake {

// What TriDrake relies on, unless the environment says otherwise: attention that reads only the picked blocks, straight from the 8-bit cache, and
// weights in the NPU's tile layout, which the CPU engine reads too.
static void settings() {
    for (auto [name, value] : {std::pair("GGML_OPENCL_FA_GMEM", "1"), {"GGML_OPENCL_TILES", "1"}})
        if (!getenv(name)) _putenv_s(name, value);
}

Device gpu_device(const char*& problem) {
    settings();
    const HMODULE library = LoadLibraryW(L"ggml-opencl.dll");
    problem = "ggml-opencl.dll was not found, or something it needs";
    if (!library) return {};
    using Registry = ggml_backend_reg_t (*)();
    const auto registry = (Registry) (void*) GetProcAddress(library, "ggml_backend_opencl_reg");
    const ggml_backend_reg_t reg = registry ? registry() : nullptr;
    problem = "no Adreno GPU";
    if (!reg || !ggml_backend_reg_dev_count(reg)) return {};
    using Shared = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    const auto shared = (Shared) ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_shared_buffer_type");
    problem = "this ggml-opencl.dll lacks TriDrake's changes";
    if (!shared) return {};
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    Device d{dev, shared(dev)}; // the library sees by a weight's name and type that it is stored as tiles
    using Paired = void (*)(ggml_tensor*);
    d.paired = (Paired) ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_tiles_in_pairs");
    if (!d.paired) return {}; // an older one, which does not know tiles of Q4_0 either
    d.silent = true;
    return d;
}

} // namespace tridrake
