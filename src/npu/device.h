// GenieX's signed NPU library.
#pragma once
#include "accel/device.h"
#include <cstddef>

namespace tridrake {

Device npu_device(); // the first NPU. The ggml backends come with ggml.dll, which is loaded here.
// Settings of the signed NPU library, unless the environment gives them: 16-bit attention math over the 8-bit cache, and no busy waiting.
// llama.cpp must not rotate the attention inputs, which would change what is stored. Call it before the first use of llama.dll or ggml.dll.
void npu_settings();

// The NPU sees all ordinary buffers (cache, working memory) through one address window; the weights are mapped outside it. What does not fit
// makes it crash, and then it may be unusable until Windows restarts.
constexpr size_t NPU_WINDOW = size_t(3000) << 20; // the library allows 3,200 MiB; the rest is for gaps between buffers

} // namespace tridrake
