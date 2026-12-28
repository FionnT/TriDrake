// One device's state in the memory of another (accel/lend.h). ggml's ordinary memory stands in for both.
#include "accel/lend.h"
#include "accel/state.h"
#include "ggml-cpu.h"
#include "test.h"
#include <cstring>

using namespace tridrake;

static Device owner_device() {
    Device d;
    d.memory = ggml_backend_cpu_buffer_type();
    return d;
}

static Device borrowing_device() {
    Device d = owner_device();
    d.around = [](ggml_backend_buffer_type_t, void* memory, size_t size, size_t behind) {
        return ggml_backend_cpu_buffer_from_ptr(memory, size - behind);
    };
    return d;
}

TEST(a_borrowed_state_is_the_same_memory) {
    constexpr int LENT = 18, ROWS = 512;
    for (int batch : {0, 256}) {
        DeviceState gpu, npu;
        CHECK(!gpu.allocate(owner_device(), ROWS, 0, 0, N_LAYER, LENT));
        CHECK(!npu.borrow(borrowing_device(), gpu, batch));
        CHECK(npu.from == 0 && npu.to == LENT && npu.rows == ROWS);
        CHECK(npu.outside() == (batch > 0));
        CHECK((npu.bytes_outside > 0) == (batch > 0));
        for (int l = 0; l < N_LAYER; ++l) {
            const int a = l / 4;
            if (is_sparse(l)) {
                CHECK(gpu.keys[a] && gpu.values[a] && gpu.index[a] && gpu.index_raw[a]);
                CHECK(bool(npu.keys[a]) == (l < LENT));
                if (l >= LENT) continue;
                CHECK(npu.keys[a]->data == gpu.keys[a]->data && npu.values[a]->data == gpu.values[a]->data);
                CHECK(npu.index[a]->data == gpu.index[a]->data && npu.index_raw[a]->data == gpu.index_raw[a]->data);
                CHECK(npu.keys[a]->buffer != gpu.keys[a]->buffer);
                CHECK(ggml_nbytes(npu.keys[a]) == ggml_nbytes(gpu.keys[a]));
            } else {
                CHECK(gpu.delta[l] && gpu.conv[l]);
                CHECK(bool(npu.delta[l]) == (l < LENT));
                if (l < LENT) CHECK(npu.delta[l]->data == gpu.delta[l]->data && npu.conv[l]->data == gpu.conv[l]->data);
            }
        }
        CHECK(npu.ngram && npu.ngram->data == gpu.ngram->data);
        // what one of them writes the other one reads, and clearing the borrowed part leaves the rest alone
        for (int l : {0, LENT - 1, LENT + 2}) memset(gpu.delta[l]->data, 1, ggml_nbytes(gpu.delta[l]));
        npu.clear();
        CHECK(*(int*) gpu.delta[0]->data == 0 && *(int*) gpu.delta[LENT - 1]->data == 0);
        CHECK(*(int*) gpu.delta[LENT + 2]->data == 0x01010101);
        npu.release(); // the owner goes on
        CHECK(*(int*) gpu.delta[LENT + 2]->data == 0x01010101);
    }
}

// The last resort if a device does not say whether it has stopped: its memory stays where it is.
TEST(an_abandoned_state_leaves_its_memory_alone) {
    DeviceState gpu;
    CHECK(!gpu.allocate(owner_device(), 256, 0));
    const ggml_backend_buffer_t buffer = gpu.delta[0]->buffer;
    auto* const x = (int*) gpu.delta[0]->data;
    *x = 7;
    gpu.abandon();
    CHECK(!gpu.delta[0] && !gpu.rows && !gpu.bytes && *x == 7);
    ggml_backend_buffer_free(buffer); // it is still there to be given back
}

TEST(a_device_that_cannot_borrow_says_so) {
    DeviceState gpu, npu;
    CHECK(!gpu.allocate(owner_device(), 256, 0, 0, N_LAYER, 4));
    CHECK(npu.borrow(owner_device(), gpu, 0));
    npu.release();
}

TEST(nothing_is_lent_unless_asked_for) {
    DeviceState all, some;
    CHECK(!all.allocate(owner_device(), 256, 0));
    CHECK(all.keys[0] && all.delta[0] && all.ngram && !all.outside());
    CHECK(!some.allocate(owner_device(), 256, 256, 27, N_LAYER));
    CHECK(!some.delta[0] && some.delta[28] && some.outside() && some.bytes_outside > 0);
}

// the first row of keys and the last one of values, of a cache with `rows` rows
static void mark(DeviceState& s, int a, int row, int value) {
    memset((char*) s.keys[a]->data + row * s.keys[a]->nb[1], value, s.keys[a]->nb[1]);
    memset((char*) s.values[a]->data + row * s.values[a]->nb[1], value + 1, s.values[a]->nb[1]);
}

static bool marked(const DeviceState& s, int a, int row, int value) {
    const auto *k = (const char*) s.keys[a]->data + row * s.keys[a]->nb[1],
               *v = (const char*) s.values[a]->data + row * s.values[a]->nb[1];
    for (size_t i = 0; i < s.keys[a]->nb[1]; ++i)
        if (k[i] != value || v[i] != value + 1) return false;
    return true;
}

TEST(a_cache_grows_and_keeps_its_rows) {
    constexpr int LENT = 13;
    DeviceState gpu, npu;
    CHECK(!gpu.allocate(owner_device(), 256, 0, 0, N_LAYER, LENT, 2048));
    CHECK(gpu.rows == 256 && gpu.most == 2048);
    CHECK(gpu.index[0]->ne[1] == 2048 / BLOCK); // the index does not move
    const size_t small = gpu.bytes;
    for (int a = 0; a < N_SPARSE; ++a)
        for (int row : {0, 100, 255}) mark(gpu, a, row, 10 + a);
    memset(gpu.delta[0]->data, 7, 64);
    const void* const index = gpu.index[9]->data;
    int layers = LENT;
    for (int rows : {512, 2048, 1024}) {
        npu.release();
        CHECK(!gpu.resize(owner_device(), rows));
        CHECK(gpu.rows == rows && gpu.keys[9]->ne[1] == rows);
        for (int a = 0; a < N_SPARSE; ++a) {
            for (int row : {0, 100, 255}) CHECK(marked(gpu, a, row, 10 + a));
            CHECK(rows == 1024 || marked(gpu, a, rows - 1, 0) || ((char*) gpu.keys[a]->data)[(rows - 1) * 544] == 0);
        }
        CHECK(*(char*) gpu.delta[0]->data == 7 && gpu.index[9]->data == index);
        // the NPU takes fewer layers every time
        layers -= 4;
        CHECK(!npu.borrow(borrowing_device(), gpu, 0, layers));
        CHECK(npu.to == layers && npu.rows == rows && npu.most == 2048);
        for (int l = 3; l < N_LAYER; l += 4) {
            CHECK(bool(npu.keys[l / 4]) == (l < layers));
            if (l < layers) CHECK(npu.keys[l / 4]->data == gpu.keys[l / 4]->data);
        }
    }
    CHECK(gpu.bytes > small);
    npu.release();
    CHECK(gpu.resize(owner_device(), 4096)); // more than it was made for
    CHECK(gpu.rows == 1024 && marked(gpu, 3, 255, 13));
    CHECK(!gpu.resize(owner_device(), 256));
    CHECK(gpu.bytes == small);
}
