// How many layers the NPU gets if the GPU holds all of them (accel/room.h).
#include "accel/room.h"
#include "test.h"
#include <cmath>

using namespace tridrake;

static int layers(double free, double layer, double cache, double more = 0) {
    return layers_for_npu(free, std::vector<double>(N_LAYER, layer), cache, more, 27);
}

// sizes in GiB: a layer in 4 bits, one of UD-Q4_K_XL, and the cache for 32,768 tokens
constexpr double SMALL = 0.51, LARGE = 0.59, CACHE = 0.35;

TEST(more_memory_gives_the_npu_more_layers) {
    int before = 0;
    for (double free = 10; free < 60; free += 0.5) {
        const int n = layers(free, SMALL, CACHE);
        CHECK(n >= before && n <= 27);
        CHECK(n == 0 || n >= 4); // fewer do not pay
        before = n;
    }
    CHECK(before == 27);
}

TEST(what_the_npu_gets_really_fits) {
    for (double cache : {0.04, 0.35, 1.4})
        for (double layer : {SMALL, LARGE}) {
            const int n = layers(31, layer, cache);
            if (n) CHECK((N_LAYER + n) * layer + cache * (1 + n / 40.) + 2 <= 31);
        }
}

TEST(the_room_follows_from_what_windows_allows) {
    CHECK(std::fabs(room_for_model(31.62, true) - 28.9) < 0.05 &&
          std::fabs(room_for_model(31.62, false) - 31.9) < 0.05);
    CHECK(room_for_model(48, true) > 46);    // 64 GB
    CHECK(room_for_model(16, false) < 15.2); // 32 GB
    CHECK(room_for_model(0, false) > 0);
}

// 32 GB with the limit raised to 80%: 25.3 GiB. Measured there with Tiiny's version: beside a GPU that writes the NPU gets 8 or 9 layers.
TEST(a_laptop_with_32_gb_and_the_raised_limit) {
    const double takes_16k = ram_for_npu_alone(19.9), takes_128k = ram_for_npu_alone(21.2);
    CHECK(takes_16k > 22.1 && takes_16k < 22.6 && takes_128k > 23.4 && takes_128k < 23.9);
    CHECK(choice_for_small({31.6, 26}, 9, takes_16k) == SmallChoice::NPU_ALONE);
    CHECK(choice_for_small({31.6, 26}, 0, takes_128k) == SmallChoice::NPU_ALONE);
    CHECK(choice_for_small({31.6, 25.5}, 9, takes_128k) == SmallChoice::NPU_AND_CPU); // would fall below 2 GiB
    CHECK(choice_for_small({31.6, 30}, 20, takes_16k) == SmallChoice::AS_ASKED);      // a small model: enough layers
    for (const double ram : {47.6, 63.6}) // the GPU writes there, whatever is free and however large the model is
        for (const int n : {0, 4, 27}) CHECK(choice_for_small({ram, 24}, n, takes_16k) == SmallChoice::AS_ASKED);
}

// On 64 GB the GPU can hold the whole model and the NPU still has all the layers it reads best.
TEST(a_laptop_with_64_gb) {
    CHECK(layers(47.3, SMALL, CACHE) == 27);
    CHECK(layers(47.3, LARGE, CACHE) == 27);
}

TEST(a_laptop_with_48_gb) {
    const int small = layers(30.9, SMALL, CACHE), large = layers(30.9, LARGE, CACHE);
    CHECK(small >= 12 && small <= 16);
    CHECK(large >= 4 && large < small);
    CHECK(layers(30.9, SMALL, 1.4) < small);      // a longer context
    CHECK(layers(30.9, SMALL, CACHE, 1) < small); // pictures
}

TEST(hybrid_charges_only_overlapping_weights_and_both_caches) {
    const std::vector<double> weights(N_LAYER, SMALL);
    CHECK(layers_for_npu(31, weights, CACHE, 0, 27, 14) == 27);
    CHECK(layers_for_npu(31, weights, CACHE, 0, 27) < 27);
    CHECK(layers_for_npu(31, weights, 1.4, 0, 27, 14) < 27);
    CHECK(layers_for_npu(20, weights, CACHE, 0, 27, 14) == 0);
}

TEST(a_laptop_with_64_gb_has_room_for_the_best_split) {
    CHECK(layers(47, SMALL, 1.4, 1) == 27);
    CHECK(layers(47, LARGE, 1.4, 1) == 27);
}

TEST(no_room_and_no_answer_from_windows) {
    CHECK(layers(20, SMALL, CACHE) == 0);
    CHECK(layers(0, SMALL, CACHE) == 0);
}

TEST(windows_knows_the_limit) {
    const Room room = graphics_room();
    if (!room.limit) return; // a computer without a GPU
    CHECK(room.used >= 0 && room.used < 1000 && room.limit < 1000);
}

// a cache that is 512K long, without the NPU
TEST(without_an_answer_from_windows_nothing_counts_as_free) {
    const bool answered = graphics_room().known;
    graphics_room_silent = true;
    CHECK(!graphics_room().known && graphics_room().limit > 0);
    CHECK(graphics_room_is_gone(-1000) == answered); // it has worked before, so something is wrong now
    graphics_room_silent = false;
    CHECK(graphics_room().known == answered && !graphics_room_is_gone(-1000));
}

// 48 GB, Tiiny's version, 1.75 GiB in reserve: 21.4 GiB are used without the NPU at 32,768 tokens
TEST(a_long_text_is_worth_another_layout) {
    auto at = [](int tokens, int rows, double free, int now) {
        std::vector<Step> otherwise;
        for (int size = 32768, n = now;; size += 32768, n = std::max(0, n - 1)) {
            otherwise.push_back({size, n < 4 ? 0 : n});
            if (size >= rows) break;
        }
        return best_layout({0, tokens, free, 0.46, 10880. * rows / 40 / (1 << 30), now}, otherwise);
    };
    CHECK(at(20000, 32768, 9.4, 19).total == 0); // too short to pay
    const Layout middle = at(130000, 163840, 7.7, 19), longer = at(261000, 262144, 6.4, 19),
                 longest = at(502000, 524288, 3.0, 19);
    for (const Layout& x : {middle, longer, longest}) CHECK(x.total > 19 && x.total <= 27 && x.shared < 19);
    CHECK(longest.shared < longer.shared && longer.shared < middle.shared);
    CHECK(at(502000, 524288, 40, 27).total == 0); // 64 GB: the NPU has all that it can use already
    CHECK(at(502000, 524288, -1, 0).total == 0);  // nothing fits
}

TEST(a_new_text_begins_with_a_short_cache_if_that_pays) {
    std::vector<Step> steps;
    for (int k = 1; k < 16; ++k) steps.push_back({32768 * k, std::max(0, 20 - (4 * k) / 3)});
    auto ms = [](int layers) {
        return 2.7 - 1.1 * layers / 27;
    };
    CHECK(best_start(2000, steps, 0, ms) == 0);      // too short to pay
    CHECK(best_start(30000, steps, 0, ms) == 32768); // one size will do
    const int start =
        best_start(500000, steps, 0, ms); // it grows on the way, and one step less may be worth more than a layer
    CHECK(start > 0 && start <= 65536);
    CHECK(best_start(500000, steps, 27, ms) == 0); // no more layers than now
    CHECK(best_start(500000, {}, 0, ms) == 0);
    // a text that fits into the second size, where the first has no more layers: no detour
    CHECK(best_start(60000, {{32768, 12}, {65536, 12}, {98304, 6}}, 0, ms) == 65536);
}

TEST(a_longer_cache_takes_layers_from_the_npu_only_if_it_must) {
    const std::vector<double> held(13, SMALL);
    CHECK(layers_to_keep(3, held, 0.35, 1) == 13);
    int before = 13;
    for (double left = 3; left > 0.5; left -= 0.1) {
        const int n = layers_to_keep(left, held, 1.4, 1);
        CHECK(n <= before && (n == 0 || n >= 4));
        // what stays free afterwards
        if (n) CHECK(left + (13 - n) * SMALL - 1.4 * (1.28 + n / 40.) >= 1 - 1e-9);
        before = n;
    }
    CHECK(before > 0 && before < 13);
    CHECK(layers_to_keep(0.7, std::vector<double>(5, LARGE), 0.7, 1) == 0); // three would be too few
    CHECK(layers_to_keep(3, {}, 0.7, 1) == 0);                              // the GPU works alone already
    CHECK(layers_to_keep(1, {}, 0.7, 1) == -1);
    CHECK(layers_to_keep(-900, held, 0.1, 1) == -1);
}
