// The model's weights in the memory of the NPU or GPU, one buffer per layer. The device only reads them. The experts lie there as tiles, which
// the CPU engine reads too (Model::share). Other matrices of 4 bits are tiles as well; for the library they are Q4_K, or Q4_0
// if they have no minimum.
//
// On the NPU they are mapped outside the address window of the working memory.
#pragma once
#include "accel/device.h"
#include "model/weights.h"
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace tridrake {

class DeviceWeights {
public:
    ~DeviceWeights() { release(); }

    // These return an error text, or nullptr.
    // load: copies layers [from, to) and, if asked, the output head. The NPU may borrow the tiles of layers before `lent`.
    const char* load(const Model& M, const Device& device, int from, int to, bool head, int lent = 0);
    // load_attention: only what a sparse layer's attention needs (attn_* and indexer.*), for the GPU (gpu/attn.h).
    const char* load_attention(const Model& M, const Device& device, int layer);
    // borrow: layers [from, to), with those tiles from their owner. The device gets copies of the other weights, which it may lay out its own way.
    const char* borrow(const Model& M, const Device& device, const DeviceWeights& owner, int from, int to);
    // refill: puts the weights of layer `from` into the tensors of `slot`, which must have the same names and shapes, so that a graph built for
    // `slot` reads them. The memory is not mapped again: it is the one-time mapping that costs seconds, not the copy.
    const char* refill(const Model& M, const Device& device, int from, int slot);
    // slot: makes room for one layer's weights under the name of `slot`, which must be N_LAYER or more, and fills it from layer `from`.
    const char* slot(const Model& M, const Device& device, int from, int slot);
    // the same, with the tensors in memory of another buffer: ordinary RAM that the device reads through Device::around (accel/lend.h)
    // Whether two layers have the same kinds of weights, so that one can take the other's place in a slot.
    static bool same_kind(const Model& M, int a, int b);
    // For measuring: the weights of `slot` whose bytes differ from those of `other`'s `other_slot`, by name.
    std::vector<std::string> differ_from(const DeviceWeights& other, int slot, int other_slot) const;
    // Writes the weights of `slot` again through the backend's own call, which flushes and copies: a device that keeps its own copy of a
    // weight should see them then. Returns how many tensors it wrote.
    int tell(int slot);
    // The whole of a slot's memory, and putting it back with one copy: a layer's weights tiled and in the layout the library left them,
    // which is what makes a refill a memcpy instead of a repack (npu/part.cpp keeps one of these for each streamed layer).
    const char* slot_image(int slot, std::vector<uint8_t>& out) const;
    const char* refill_image(int slot, const std::vector<uint8_t>& bytes);
    void give_back(int from, int to = N_LAYER); // layers [from, to); the output head stays
    std::pair<const uint8_t*, size_t>
    memory(int layer) const; // where a layer that was loaded lies; {nullptr, 0} if it is not here
    double gib(int layer) const;
    void release();
    void abandon(); // forgets the memory without giving it back

    // GB that a GPU that writes needs beyond Model::shared_gb(), because some matrices of 4 bits have to get 8 there (Device::alike)
    static double widened_gb(const Model& M);

    ggml_tensor* get(const std::string& name) const; // nullptr if it was not loaded
    ggml_tensor* get(int layer, const char* name) const;
    std::map<std::string, Model::TilesAt> experts() const; // their tiles, by name
    // The same for a slot whose bytes were kept as an image: the tiles lie in `image`, under `layer`'s names. Empty if there is no such slot.
    std::map<std::string, Model::TilesAt> experts_in(int slot, int layer, const std::vector<uint8_t>& image) const;

    bool pairs(const ggml_tensor* t) const { return in_pairs.count(t); } // how its tiles lie, see math/tiles.h

    size_t bytes = 0;
    // false: load() leaves out what the CPU computes for the NPU, the routed experts, 92% of the model, and the output head. Set it before
    bool routed = true;

private:
    struct Part {
        ggml_context* tensors;
        ggml_backend_buffer_t buffer;
        int layer = -1;  // or -1: the output head
        int source = -1; // the layer whose weights lie here, if it is not `layer` (refill)
        int tiles = 0;   // so many of the tensors, from the first one on, can be borrowed
        size_t lent = 0; // bytes
    };

    const char* load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer = -1,
                     size_t tiles = 0);
    // the same, with each weight under the name that `as` gives it, and `source` as the layer it comes from
    const char* load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer, size_t tiles,
                     const std::function<std::string(const std::string&)>& as, int source, ggml_backend_buffer_t lent = nullptr);
    // the weights of `names`, into the tensors that `as` gives their names in by_name
    const char* fill(const Model& M, const Device& device, const std::vector<std::string>& names,
                     const std::function<std::string(const std::string&)>& as, size_t tiles = 0);

    std::vector<Part> parts;
    std::map<std::string, ggml_tensor*> by_name;
    std::set<std::string> experts_here; // copied, not borrowed
    std::set<const ggml_tensor*> in_pairs;
};

} // namespace tridrake
