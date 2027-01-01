// The NPU as part of a reader (docs/NPU.md). ggml.dll is loaded only when it is used.
#pragma once
#include "accel/part.h"
#include "gpu/attn.h"
#include "npu/graph.h"

namespace tridrake {

class NpuPart : public Part {
public:
    // owner: the GPU, if it holds these layers too. from: the layers before that the CPU reads itself (StreamReader)
    // gpu_attention: the attention of the sparse layers runs on the GPU, with their cache in the GPU's memory; the NPU keeps
    // everything else and its own cache is not allocated (--gpu-attn). gpu_attn_q4: Q4_0 keys and values in that cache.
    explicit NpuPart(int to = N_LAYER, const Part* owner = nullptr, int from = 0, bool gpu_attention = false,
                     bool gpu_attn_q4 = false)
        : Part("NPU", from, to, from, owner), gpu_attention(gpu_attention), gpu_attn_q4(gpu_attn_q4) {
        state.no_cache = gpu_attention;
    }

    // The GPU's attention, opened before the first batch: its cache is as long as the NPU's state. nullptr on error.
    const char* open_gpu();
    // with --gpu-attn the cache is in the GPU's memory, which the CPU sees too: the writer uses it in place
    bool cache_lendable() const override { return gpu_attention || Part::cache_lendable(); }

    bool gpu_attention = false, gpu_attn_q4 = false;
    std::unique_ptr<GpuAttn> gpu; // nullptr until the GPU's attention is opened
    std::string gpu_error;        // why the GPU's attention could not be opened

    // Room for the layers [from, to) that the NPU reads out of slots instead of holding them: one slot for each kind of layer there.
    // Returns an error text, or nullptr. Needs the weights of the resident layers to be there already.
    const char* make_slots(Model& M, int from, int to, int most);

    // The slot that layer reads its weights from, or -1 if it is not streamed.
    int slot_of(int layer) const;

    // Puts that layer's weights into its slot, if another layer's are there now. Returns an error text, or nullptr.
    const char* stream(int layer);

    // The same when the layer's image is there: one memcpy into its slot and no call into the library, so it may run on another thread while
    // the device computes a layer out of another slot (StreamReader::npu_read overlaps it that way).
    const char* stream_copy(int layer);

    // Keeps the tiled weights of a streamed layer in ordinary memory, taken from its slot after the library has used them, so that the next
    // refill of that layer is one copy instead of a repack. Costs a layer's worth of RAM each, which the tiles it replaces would take anyway.
    const char* keep_image(int layer);
    size_t images_bytes() const {
        size_t n = 0;
        for (const auto& [l, v] : images) n += v.size();
        return n;
    }

    // What the slots cost in the device's memory.
    size_t slots_bytes() const { return slot_bytes; }

    // The image of a streamed layer, or nullptr while it has none.
    const std::vector<uint8_t>* image_of(int layer) const {
        const auto it = images.find(layer);
        return it == images.end() ? nullptr : &it->second;
    }
    bool images_of(int from, int to) const {
        for (int l = from; l < to; ++l)
            if (!images.count(l)) return false;
        return from < to;
    }
    bool has_image(int layer) const { return images.count(layer) != 0; }

protected:
    std::unique_ptr<LayerGraph> make_npu_graph(int max_tokens);

    // Longer contexts keep their keys and values outside the NPU's address window. Short texts read quicker inside it.
    static constexpr int IN_WINDOW = 131072;

    Device find() override;

    const char* missing() override { return problem; }

    int fresh_rows(int rows) override;
    std::unique_ptr<LayerGraph> make_graph() override;
    const char* take_working_memory() override;
    bool before_close() override;

    virtual const char* measure(size_t& size) { return npu->measure(size); }

    const char* after_first_batch() override;

    NpuGraph* npu = nullptr; // `graph`
    const char* problem = "no HTP device";

    struct Slot {
        int index;  // the layer number its tensors are named after, N_LAYER and up
        int source; // the layer whose weights lie there now
        int kind;   // which kind of layer it holds; two slots of a kind take turns
    };

    // The tiled weights of a streamed layer, as the slot's memory should look, keyed by layer
    std::map<int, std::vector<uint8_t>> images;

    std::vector<Slot> slots; // for the layers that are shifted in, one for each kind
    std::vector<int> slot_for; // per layer: which of them, or -1
    size_t slot_bytes = 0;
};

} // namespace tridrake
