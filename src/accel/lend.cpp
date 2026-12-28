#include "accel/lend.h"
#include "ggml-alloc.h"
#include <utility>
#include <vector>

namespace tridrake {

// The NPU library takes memory in pieces of 2 MiB and wants a page behind the data.
constexpr size_t PIECE = 2 << 20, BEHIND = 8192;

Lendable lendable(ggml_context* tensors, int count, ggml_backend_buffer_type_t memory) {
    const size_t align = ggml_backend_buft_get_alignment(memory);
    std::vector<std::pair<ggml_tensor*, size_t>> places;
    size_t at = 0;
    Lendable made;
    auto end_of_lent = [&] {
        made.lent = at = GGML_PAD(at + BEHIND, PIECE);
    };
    for (ggml_tensor* t = ggml_get_first_tensor(tensors); t; t = ggml_get_next_tensor(tensors, t)) {
        if ((int) places.size() == count) end_of_lent();
        places.push_back({t, at});
        at += GGML_PAD(ggml_backend_buft_get_alloc_size(memory, t), align);
    }
    if ((int) places.size() <= count) end_of_lent();
    if (at > ggml_backend_buft_get_max_size(memory)) return {};
    made.buffer = ggml_backend_buft_alloc_buffer(memory, at);
    if (!made.buffer) return {};
    auto* const base = (char*) ggml_backend_buffer_get_base(made.buffer);
    for (auto [t, place] : places) ggml_backend_tensor_alloc(made.buffer, t, base + place);
    return made;
}

ggml_backend_buffer_t borrowed(const Device& device, const Lendable& owner) {
    if (!device.around) return nullptr;
    return device.around(device.memory, ggml_backend_buffer_get_base(owner.buffer), owner.lent, BEHIND);
}

ggml_tensor* twin(ggml_context* tensors, const ggml_tensor* t, ggml_backend_buffer_t buffer) {
    ggml_tensor* x = ggml_new_tensor(tensors, t->type, ggml_n_dims(t), t->ne);
    ggml_set_name(x, t->name);
    ggml_backend_tensor_alloc(buffer, x, t->data);
    return x;
}

} // namespace tridrake
