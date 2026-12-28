// Memory that belongs to one device and that another one uses too. So the GPU can hold all layers, to write with them, while the NPU reads
// the first ones, and nothing is in RAM twice. Windows counts it for both all the same (accel/room.h).
#pragma once
#include "accel/device.h"
#include "ggml.h"

namespace tridrake {

// Memory for these tensors in one buffer, whose beginning can be borrowed.
struct Lendable {
    ggml_backend_buffer_t buffer = nullptr; // nullptr if there is no memory
    size_t lent = 0; // bytes: the first `count` tensors, and room that a borrower needs behind them
};

Lendable lendable(ggml_context* tensors, int count, ggml_backend_buffer_type_t memory);

// `device`'s own buffer around the lent part; the owner must live longer. nullptr if the device refuses.
ggml_backend_buffer_t borrowed(const Device& device, const Lendable& owner);

// a tensor at the same address, in that buffer
ggml_tensor* twin(ggml_context* tensors, const ggml_tensor* t, ggml_backend_buffer_t buffer);

} // namespace tridrake
