// The NPU as part of a reader (docs/NPU.md). ggml.dll is loaded only when it is used.
#pragma once
#include "accel/part.h"
#include "npu/graph.h"

namespace tridrake {

class NpuPart : public Part {
public:
    // owner: the GPU, if it holds these layers too
    explicit NpuPart(int to = N_LAYER, const Part* owner = nullptr) : Part("NPU", 0, to, 0, owner) {}

protected:
    std::unique_ptr<LayerGraph> make_npu_graph(int max_tokens);

    // Longer contexts keep their keys and values outside the NPU's address window. Short texts read quicker inside it.
    static constexpr int IN_WINDOW = 131072;

    Device find() override;

    const char* missing() override { return problem; }

    int fresh_rows(int rows) override;
    std::unique_ptr<LayerGraph> make_graph() override;
    const char* take_working_memory() override;

    virtual const char* measure(size_t& size) { return npu->measure(size); }

    const char* after_first_batch() override;

    NpuGraph* npu = nullptr; // `graph`
    const char* problem = "no HTP device";
};

} // namespace tridrake
