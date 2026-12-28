#include "npu/llama_reader.h"
#include "test.h"

using namespace tridrake;

// the NPU may go on only from a text that is the start of the new one and whose cache rows nobody has overwritten
TEST(npu_goes_on_only_from_rows_that_are_still_its_own) {
    const std::vector<int> seen{1, 2, 3}, longer{1, 2, 3, 4}, other{1, 2, 9, 4};
    CHECK(Reader::known(seen, longer, INT_MAX) == 3);
    CHECK(Reader::known(seen, longer, 3) == 3); // the engine wrote behind it: the answer
    CHECK(Reader::known(seen, longer, 2) == 0);
    CHECK(Reader::known(seen, longer, 0) == 0); // another conversation on the CPU
    CHECK(Reader::known(seen, other, INT_MAX) == 0);
    CHECK(Reader::known(seen, seen, INT_MAX) == 0); // nothing new: the logits have to be computed again
    CHECK(Reader::known({}, longer, INT_MAX) == 0);
}

// buffer sizes in MiB: 64K has run; 128K in batches of 2,048 crashed the NPU
TEST(npu_refuses_buffers_beyond_its_address_window) {
    CHECK(LlamaReader::batch_for(4096) == 2048);
    CHECK(LlamaReader::batch_for(65536) == 2048);
    CHECK(LlamaReader::batch_for(131072) == 1024);
    CHECK(LlamaReader::batch_for(262144) == 512);
    CHECK(LlamaReader::fits(size_t(1979) << 20, 2048));
    CHECK(!LlamaReader::fits(size_t(3475) << 20, 2048));
}
