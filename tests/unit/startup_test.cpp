// What the main thread must leave alone while a reader still starts on a thread of its own
#include "gpu/writer.h"
#include "test.h"

using namespace tridrake;

namespace {

struct Fake : Reader {
    Fake() : Reader("fake") {}

    Cost cost() const override { return {0, 0}; }

    bool open(const char*, int, Model&) override { return true; }

    void close() override {}

    bool give(Engine&, Drafter*) override { return false; }

    void clear() override {}

    bool own(const std::vector<int>&, int, const std::function<void(int, const float*)>&) override { return false; }

    bool step(const std::vector<int>&, int, int, int) override {
        ++steps;
        return true;
    }

    int steps = 0;
};

// its programs are there already, but the start-up is not over
struct Starting : GpuPart {
    Starting() : GpuPart(0, MAX_TOKENS, true) { writing = std::make_unique<GpuSteps>(weights, state); }
};

} // namespace

TEST(a_reader_knows_no_text_before_it_is_ready) {
    Fake r;
    r.seen = {1, 2, 3}; // the start-up is at work with this
    const std::vector<int> text{1, 2, 3, 4};
    CHECK(r.known(text) == 0);
    r.stage = Reader::READY;
    CHECK(r.known(text) == 3);
    r.stage = Reader::FAILED;
    CHECK(r.known(text) == 0);
}

// Its processors may have given back memory that a batch needs.
TEST(a_reader_that_has_failed_reads_nothing) {
    Fake r;
    const std::vector<int> text{1, 2, 3, 4};
    r.stage = Reader::FAILED;
    CHECK(!r.read(text, 0) && !r.steps);
    r.stage = Reader::READY;
    r.min_free = 0;
    CHECK(r.read(text, 0) && r.steps == 1);
}

// Without the question for ready() both calls take the lock of a part that is not open yet, and the program crashes.
TEST(the_gpu_does_not_prepare_to_write_before_it_is_ready) {
    auto part = std::make_unique<Starting>();
    GpuPart& gpu = *part;
    std::vector<std::unique_ptr<Part>> parts;
    parts.push_back(std::move(part));
    GraphReader reader("GPU", {0, 0}, std::move(parts));
    const auto model = std::make_unique<Model>();
    GpuWriter writer(reader, gpu, *model);
    CHECK(gpu.steps() && !reader.ready());
    writer.wake();
    alignas(Drafter) static char nobody[sizeof(Drafter)]; // it must not even be looked at
    writer.prepare(reinterpret_cast<Drafter&>(nobody));
    CHECK(!gpu.steps()->P.err);
}
