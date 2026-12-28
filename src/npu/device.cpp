#include "npu/device.h"
#include "npu/borrow.h"
#include "ggml.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace tridrake {

// marks of ggml's Hexagon backend in ggml_tensor::extra: a weight; already in the NPU's tile layout
constexpr uintptr_t WEIGHT = 1, TILED = 2;

Device npu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), "HTP"))
            return {d, ggml_backend_dev_buffer_type(d), [](ggml_tensor* t) { t->extra = (void*) (WEIGHT | TILED); },
                    npu_around};
    }
    return {};
}

void npu_settings() {
    for (auto [name, value] :
         {std::pair("GGML_HEXAGON_FA_SELECT", "2"), {"GGML_HEXAGON_OPPOLL", "0"}, {"LLAMA_ATTN_ROT_DISABLE", "1"}})
        if (!getenv(name)) _putenv_s(name, value);
}

} // namespace tridrake
