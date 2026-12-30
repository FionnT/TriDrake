// The NPU reads the layers that fit into its memory, the CPU the ones before them (--allow-partial, docs/GPU.md).
//
// For a model that is a little too large for NPU and GPU together: 19.9 GB on a machine with 32 GB, where Windows lets them use 15.8. The NPU takes
// layers [cpu_layers, 40) and the CPU the rest. For every batch the CPU reads its layers first (Engine::forward with `layers`) and leaves the four
// streams; the NPU goes on from them, as it does in the writer's hybrid mode (gpu/writer.cpp). Afterwards the engine has the state of the CPU's
// layers already; the reader's part of it is copied over (give). The CPU uses the NPU's experts from the NPU's memory, as in GraphReader, and builds
// tiles of its own layers in RAM.
//
// Writing stays on the CPU: the GPU's writer needs all 40 layers (docs/GPU.md).
#pragma once
#include "accel/part.h"
#include "accel/reader.h"
#include "cpu/engine.h"

namespace tridrake {

class PartialReader : public Reader {
public:
    // cpu_layers: layers [0, cpu_layers) that the CPU reads itself; 2 at least, the n-gram layer is the CPU's
    explicit PartialReader(int cpu_layers);

    ~PartialReader() override { close(); }

    Cost cost() const override;

    bool open(const char* path, int ctx, Model& M) override;
    void close() override;
    bool give(Engine& e, Drafter* d) override;

    bool takes() const override { return true; }
    bool take(Engine& e) override;

    void engine_ready(Engine& e) override { eng = &e; }

    void clear() override;

    bool own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) override;

    const int cpu_layers;
    // tokens per batch: the CPU reads its layers in passes of 32, the NPU takes the whole batch in one graph
    static constexpr int BATCH = 512;

private:
    bool step(const std::vector<int>& all, int pos, int n, int features) override;

    void bring_up();
    void hand_over(Engine& e); // the state of the part's layers, into the engine
    void take_back(Engine& e); // and the other way

    std::unique_ptr<Part> part;
    Model* model = nullptr;
    Engine* eng = nullptr;
    std::vector<float> flow; // the streams of a batch, for the NPU
    std::vector<float> logits;
    int synced = 0; // rows of the part's layers whose keys and values equal the engine's
};

} // namespace tridrake
