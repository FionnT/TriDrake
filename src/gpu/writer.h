// The GPU writes: steps.h works in the memory of the reader that runs there. docs/GPU.md
#pragma once
#include "accel/graph_reader.h"
#include "base/awake.h"
#include "cpu/writer.h"
#include "cpu/engine.h"
#include "gpu/part.h"
#include "model/ngram.h"
#include <cstdint>
#include <optional>

namespace tridrake {

class GpuWriter : public Writer {
public:
    // part: the reader's, made for writing, with the state of all layers. begin() and end() need the state and so the whole reader. In between
    // only the GPU is locked, and if the reader uses the NPU too, its heartbeat goes on.
    GpuWriter(GraphReader& reader, GpuPart& part, const Model& model)
        : Writer(part.cpu_prefix ? "CPU+GPU" : "GPU"), reader(reader), part(part), ahead(model), M(model) {}

    void wake() override;
    bool begin(Engine& e) override;
    void predict(const int* tokens, int count) override;
    int reuse(int next, int* tokens, int limit) const override;
    bool pass(Engine& e, const int* tokens, int rows) override;

    const float* scores(int row) const override { return part.steps()->logits(row); }

    int best(int row) const override { return part.steps()->best(row); }

    void commit(Engine& e, int k) override;
    bool end(Engine& e) override;

    int most() const override { return GpuSteps::MOST; }

    // A further guess costs less here than on the CPU, 3 to 4 ms of 40. Chosen by replaying 4,198 recorded positions: docs/GPU.md
    DraftPolicy policy() const override { return {MOST_GUESSES, 0.3f}; }

    void prepare(Drafter& d) override; // does nothing until the reader is ready
    bool draft(Engine& e, Drafter& d, int next, int count) override;
    bool keep_up(Engine& e, Drafter& d) override;

    void fail_program(int after, bool lost) override { part.steps()->P.break_after(after, lost); }

    int unfinished() const override { return part.steps()->P.unfinished; }

    // measurements, in ms since begin(): fetching the rows of the two tables, giving the GPU its work, waiting for it, and what the drafter reads
    double rows_ms = 0, send_ms = 0, wait_ms = 0, features_ms = 0, drafts_ms = 0, drafts_wait_ms = 0;
    int passes = 0;

private:
    static constexpr int MOST_GUESSES = GpuSteps::MOST - 1;

    bool pipeline = false;
    Buffer<float> proposed_delta;
    std::vector<int> predicted, proposed;
    int proposed_at = -1, attempts = 0, hits = 0, reused_rows = 0;
    double ahead_ms = 0;
    Engine* split_engine = nullptr;
    Engine::Snap initial;
    bool fail(Engine& e, const char* what);
    void leave_the_gpu(Engine& e);           // for good, because it may still be writing
    void keep_features(Engine& e, int rows); // of the last pass, for the drafter on the CPU
    // The CPU goes on with the draft model. had: tokens it knew before the step that failed
    void drafts_failed(Engine& e, Drafter& d, const char* what, int had);
    void rest(); // the calling thread goes back to where it belongs

    GraphReader& reader;
    GpuPart& part;
    NgramAhead ahead;
    int ahead_of = -1; // the position whose rows it fetches: the next token's, while the drafts are made
    std::unique_ptr<GpuDrafts> drafts;
    bool drafting = false, no_drafts = false;
    bool given_up = false;   // the driver has refused something: until the program ends the CPU writes
    bool cpu_drafts = false; // for the rest of this answer
    int draft_calls = 0;     // since begin()
    uintptr_t core = 0;      // where the calling thread belongs
    std::optional<Awake> awake;
    const Model& M;
};

} // namespace tridrake
