// The GPU, through ggml's OpenCL library with our changes (third_party/patches/llama-gpu-long.patch, docs/GPU.md).
#pragma once
#include "accel/device.h"

namespace tridrake {

// Loads ggml-opencl.dll from the DLL path. Without our changes it is of no use here; `problem` then says what is wrong.
Device gpu_device(const char*& problem);

} // namespace tridrake
