// The reader for a model that does not fit in what NPU and GPU may use (--stream, docs/STREAM.md).
//
// On a 32 GB laptop Windows lets them use 15.8 GiB, and the model takes 19.9 GB. The CPU reads the first two layers, the n-gram layer and the
// one before it; the NPU reads the other 38. The layers between them, which the CPU would otherwise read whole, are shifted into the NPU one at
// a time: two slots for each kind of layer, refilled with the next layer's weights as the batch goes down the stack. An image of each of those
// layers, taken once, makes a refill a copy, and it serves as the CPU's own expert tiles too.
//
// The CPU's layers of one batch are computed while the NPU reads the batch before it. Afterwards the engine has the state of the CPU's layers
// already; the reader's part of it is copied over (give). The CPU uses the NPU's experts from the NPU's memory, as in GraphReader, and its own
// tiles for the two layers it reads.
//
// Writing stays on the CPU: the GPU's writer needs all 40 layers (docs/GPU.md).
#pragma once
#include "accel/part.h"
#include "accel/reader.h"
#include "cpu/engine.h"

namespace tridrake {

class NpuPart;

class StreamReader : public Reader {
public:
    // cpu_layers: layers [0, cpu_layers) that the CPU would read whole without the slots; 2 at least, the n-gram layer is the CPU's
    // gpu_attention, gpu_attn_q4: the sparse layers' attention on the GPU, with its cache in the GPU's memory (--gpu-attn)
    explicit StreamReader(int cpu_layers, bool gpu_attention = false, bool gpu_attn_q4 = false);

    ~StreamReader() override { close(); }

    Cost cost() const override;

    bool open(const char* path, int ctx, Model& M) override;
    void close() override;
    bool give(Engine& e, Drafter* d) override;

    bool takes() const override { return true; }
    bool take(Engine& e) override;

    // With --gpu-attn the cache is the GPU's, which the CPU sees too: the engine uses it in place
    bool lends_cache() const override { return part && part->cache_lendable(); }
    void lend_cache(Engine& e) override;

    void engine_ready(Engine& e) override { eng = &e; }

    // The layers whose expert tiles the CPU keeps in ordinary memory: the shifted-in ones read them from their images instead (share_images)
    int cpu_layers_here() const override { return images_here ? stream_from : resident_from; }
    // until the images exist the engine has no expert tiles for the shifted-in layers: the first text goes through the reader
    bool needs_warmup() const override { return !images_shared; }

    void clear() override;
    void read_finished() override;
    // The engine has read its layers of what was read so far. If the read was stopped, it gets the others too, so that its state is whole.
    bool drain() override;
    // This reader computes the CPU's layers itself, so a read that fails leaves the engine somewhere else than it was.
    bool moves_engine() const override { return true; }

    bool own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) override;

    const int cpu_layers;
    // Tokens per batch: the CPU reads its layers in passes of 32, the NPU takes the whole batch in one graph. Every shifted-in layer costs a
    // copy of its weights and the building of its graph once per batch, so a batch as large as the NPU takes is the cheapest per token.
    static constexpr int BATCH = 1568;
    // how many layers' worth of memory the shifted-in prefix may take: two slots for each kind of layer there, so that one can be filled
    // while the device computes out of the other (NpuPart::stream_copy)
    static constexpr int SLOTS = 4;

private:
    bool step(const std::vector<int>& all, int pos, int n, int features) override;

    void bring_up();
    // The images of the shifted-in layers are the NPU's own tiles, so the engine writes with them instead of tiles of its own
    void share_images();
    // The CPU's layers of one batch, into `to`. Runs on a thread of its own while the NPU takes the batch before it.
    void cpu_pass(const std::vector<int>& all, int pos, int n, float* to);
    // Gives back the pass that was computed ahead, if the read did not go on there
    void undo_ahead();
    void hand_over(Engine& e); // the state of the part's layers, into the engine
    // the layers of these n tokens that the NPU reads: the streamed ones one at a time out of their slots, then the ones it holds
    const char* npu_read(const float* streams, int pos, int n, int logits, std::vector<float>* out,
                         std::vector<float>* features, int wanted);

    std::unique_ptr<Part> part;
    NpuPart* npu = nullptr; // the same, for the slots
    bool gpu_attention = false, gpu_attn_q4 = false;
    Model* model = nullptr;
    Engine* eng = nullptr;
    std::vector<float> flow; // the streams of two batches, for the NPU
    std::vector<float> logits;
    int synced = 0; // rows of the part's layers whose keys and values equal the engine's

    // The layers that the NPU does not hold and shifts in one at a time: [stream_from, resident_from). The CPU keeps the layers before
    // stream_from.
    int stream_from = 0, resident_from = 0;
    bool images_here = false;   // an image of each shifted-in layer, in RAM, for the refills
    bool images_shared = false; // and the engine has their experts, to write with
    std::vector<float> scratch[2]; // where one streamed layer leaves its streams for the next

    // The CPU's layers of the batch that comes next, computed while the NPU takes this one: they depend only on the CPU's own state.
    struct Ahead {
        int pos = -1, n = 0, slot = 0;
        std::thread thread;
        Engine::Snap snap; // the engine before that pass, to undo it if the read stops there
        bool pending() const { return pos >= 0; }
    } ahead;
    int batches = 0;    // batches of this read, for the two halves of `flow`
    int capture_saved = -1; // the engine's capture flag, which the CPU's pass must not see
};

} // namespace tridrake
