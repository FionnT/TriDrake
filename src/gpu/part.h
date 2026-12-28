// The GPU as part of a reader (docs/GPU.md). It can go over a long cache on its own, so every batch is one graph.
#pragma once
#include "accel/part.h"
#include "gpu/drafts.h"

namespace tridrake {

class GpuPart : public Part {
public:
    // Working memory grows with context x batch.
    static constexpr int MAX_TOKENS = 512;

    // writes: it can also write, with the whole state and weights starting at cpu_prefix.
    explicit GpuPart(int from = 0, int max_tokens = MAX_TOKENS, bool writes = false)
        : Part("GPU", from, N_LAYER, writes ? 0 : from), max_tokens(max_tokens), writes(writes) {}

    // nullptr if it only reads. Another thread makes them during the start-up, so ask the reader's ready() first.
    GpuSteps* steps() const { return writing.get(); }

private:
    Device find() override;

    const char* missing() override { return problem; }

    std::unique_ptr<LayerGraph> make_graph() override;

    const char* after_first_batch() override;

    void moved() override {
        if (writing) writing->moved();
    }

    bool before_close() override {
        const bool stopped = !writing || writing->P.close();
        writing.reset();
        return stopped;
    }

    void leaving(int from, int to) override {
        if (writing) writing->leaving(from, to);
    }

    const char* returned() override { return writing ? writing->returned() : nullptr; }

    const int max_tokens;
    const bool writes;
    const char* problem = "";

protected:
    std::unique_ptr<GpuSteps> writing; // a test brings its own
};

} // namespace tridrake
