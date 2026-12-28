// A processor that reads prompts through a ggml library of its own.
#pragma once
#include "ggml-backend.h"

namespace tridrake {

struct Device {
    ggml_backend_dev_t dev = nullptr; // nullptr: this computer has none, or its library is missing
    // Memory for weights and state. The CPU sees it too: tensor->data can be read and written while no graph runs.
    ggml_backend_buffer_type_t memory = nullptr;
    void (*tiled)(ggml_tensor*) = nullptr; // tells the library that this weight already lies there as tiles
    // a buffer of this device around memory of another one, see accel/lend.h; nullptr if the device cannot do that
    ggml_backend_buffer_t (*around)(ggml_backend_buffer_type_t, void* memory, size_t size, size_t behind) = nullptr;
    // tells the library that the tiles of this weight lie in pairs (math/tiles.h). nullptr: the device takes only the NPU's form
    void (*paired)(ggml_tensor*) = nullptr;
    bool silent = false; // when memory runs out it computes nonsense and reports no error (accel/room.h)
    bool alike = false;  // matrices that one program of the GPU writer takes together must have the same number of bits
};

} // namespace tridrake
