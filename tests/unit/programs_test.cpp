// The GPU's programs when the driver refuses something (gpu/programs.h). The functions below play the driver.
#include "gpu/programs.h"
#include "ggml.h"
#include "test.h"

using namespace tridrake;

namespace {

struct Driver {
    int asked = 0, waits = 0; // programs that it was to take, and calls to clFinish
    int refuses = -1;         // this one of them
    bool stuck = false;       // clFinish fails
    bool no_memory = false;   // it does not take the address of a cache
    int memory = 0;           // pieces that it has given and not got back
} driver;

const cl::Functions* functions() {
    static cl::Functions f = {};
    f.clEnqueueNDRangeKernel = [](cl::Handle, cl::Handle, uint32_t, const size_t*, const size_t*, const size_t*,
                                  uint32_t, const cl::Handle*, cl::Handle*) -> cl::Int {
        return driver.asked++ == driver.refuses ? -5 : 0;
    };
    f.clFlush = [](cl::Handle) -> cl::Int {
        return 0;
    };
    f.clFinish = [](cl::Handle) -> cl::Int {
        ++driver.waits;
        return driver.stuck ? -36 : 0;
    };
    f.clCreateKernel = [](cl::Handle, const char*, cl::Int* e) -> cl::Handle {
        *e = 0;
        return &driver;
    };
    f.clGetKernelWorkGroupInfo = [](cl::Handle, cl::Handle, uint32_t, size_t, void* to, size_t*) -> cl::Int {
        *(size_t*) to = 64;
        return 0;
    };
    f.clSetKernelArgSVMPointer = [](cl::Handle, uint32_t, const void*) -> cl::Int {
        return driver.no_memory ? -38 : 0;
    };
    f.clSVMAlloc = [](cl::Handle, uint64_t, size_t bytes, uint32_t) -> void* {
        ++driver.memory;
        return malloc(bytes);
    };
    f.clSVMFree = [](cl::Handle, void* p) {
        --driver.memory;
        free(p);
    };
    return &f;
}

const Programs::Call SOME = {nullptr, 1, 64, 0, "some program"};

int started(Programs& P, int count) {
    int n = 0;
    for (int i = 0; i < count; ++i) n += P.start(SOME, 1);
    return n;
}

} // namespace

TEST(after_a_refused_program_the_gpu_gets_no_more_until_it_has_stopped) {
    driver = {};
    driver.refuses = 2;
    Programs P;
    P.attach(functions(), nullptr);
    CHECK(started(P, 5) == 2 && driver.asked == 3);
    CHECK(P.err && P.unfinished == 2 && !driver.waits);
    CHECK(P.drain() && driver.waits == 1);
    CHECK(!P.err && !P.unfinished);
    CHECK(started(P, 5) == 5 && P.finish() && !P.unfinished);
}

TEST(a_gpu_that_does_not_say_that_it_has_stopped_is_not_trusted) {
    driver = {};
    Programs P;
    P.attach(functions(), nullptr);
    CHECK(started(P, 3) == 3);
    driver.stuck = true;
    CHECK(!P.finish() && P.err);
    CHECK(!P.drain() && P.err && P.unfinished == 3);
    CHECK(!started(P, 1) && driver.asked == 3);
    driver.stuck = false; // the second try succeeds
    CHECK(P.drain() && !P.err && started(P, 1) == 1);
}

TEST(a_program_that_does_not_know_where_the_cache_is_never_runs) {
    driver = {};
    ggml_tensor cache = {};
    ggml_tensor* const at = &cache;
    Programs P;
    P.attach(functions(), nullptr);
    Programs::Sequence all;
    P.add(all, 1, "reads the cache", 1, 0, Programs::Movable{&at});
    CHECK(!P.err && all.size() == 1);
    driver.no_memory = true;
    P.moved();
    CHECK(P.err && !P.start(all[0], 1) && !driver.asked);
    CHECK(P.drain() && P.err && !P.start(all[0], 1) && !driver.asked); // waiting does not help
    driver.no_memory = false;
    P.moved();
    CHECK(P.drain() && !P.err && P.start(all[0], 1));
}

TEST(memory_is_not_given_back_while_the_gpu_may_be_at_work_in_it) {
    for (const bool stuck : {false, true}) {
        driver = {};
        Programs P;
        P.attach(functions(), nullptr, &driver);
        float* const x = P.take<float>(4);
        CHECK(x && driver.memory == 1 && started(P, 1) == 1);
        driver.stuck = stuck;
        CHECK(P.close() == !stuck && driver.memory == stuck);
        CHECK(P.close()); // nothing is left to do
        if (stuck) free(x);
    }
}

TEST(a_program_fails_on_purpose) {
    driver = {};
    Programs P;
    P.attach(functions(), nullptr);
    P.break_after(3, false);
    CHECK(started(P, 5) == 3 && driver.asked == 3 && P.on_purpose && P.unfinished == 3);
    CHECK(P.drain() && !P.on_purpose && started(P, 5) == 5); // only once
    P.break_after(0, true);
    CHECK(!started(P, 1) && !P.finish() && !P.drain() && P.err);
}
