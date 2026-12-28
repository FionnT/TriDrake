// Guesses copied from the text (draft/copies.h)
#include "draft/copies.h"
#include "test.h"
#include <numeric>
#include <random>

using namespace tridrake;

static std::vector<int> numbers(int from, int count) {
    std::vector<int> v(count);
    std::iota(v.begin(), v.end(), from);
    return v;
}

TEST(what_followed_before_is_guessed_again) {
    std::vector<int> text = numbers(100, 50);
    text.insert(text.end(), {1, 2, 3});
    for (int i = 0; i < 7; ++i) text.push_back(110 + i);
    Copies c;
    c.follow(text);
    int out[7] = {};
    CHECK(c.guess(117, 7, out) == Copies::USUAL); // eight tokens are the same: not certain yet
    for (int i = 0; i < Copies::USUAL; ++i) CHECK(out[i] == 118 + i);
    CHECK(c.guess(117, 3, out) == 3);
    CHECK(c.guess(118, 7, out) == 0); // the key ends differently
    for (int i = 117; i < 122; ++i) text.push_back(i);
    c.follow(text);
    CHECK(c.guess(122, 7, out) == 7 && out[0] == 123 && out[6] == 129);
}

TEST(the_latest_place_counts) {
    std::vector<int> text = numbers(100, 20);
    for (int follows : {7, 8}) {
        for (int i = 0; i < 10; ++i) text.push_back(100 + i);
        text.push_back(follows);
    }
    for (int i = 0; i < 9; ++i) text.push_back(100 + i);
    Copies c;
    c.follow(text);
    int out[7];
    CHECK(c.guess(109, 7, out) > 0 && out[0] == 8);
}

TEST(wrong_copies_make_it_stricter) {
    std::vector<int> text = numbers(100, 60);
    text.push_back(5);
    for (int i = 0; i < 20; ++i) text.push_back(100 + i);
    Copies c;
    c.follow(text);
    int out[7];
    CHECK(c.guess(120, 7, out) == 7);
    c.result(0);
    CHECK(c.guess(120, 7, out) == 7); // 21 are the same, 16 are needed
    c.result(1);
    CHECK(c.guess(120, 7, out) == 0); // now 32
    c.result(7);
    CHECK(c.guess(120, 7, out) == 7);
}

// A text that grows ends with the same guesses as one that is there at once. Only an older place can be lost in the smaller table.
TEST(short_and_growing_texts) {
    Copies c;
    int out[7];
    std::vector<int> text;
    c.follow(text);
    CHECK(c.guess(1, 7, out) == 0);
    std::mt19937 random(1);
    size_t copied = 0;
    for (int i = 0; i < 40000; ++i) {
        text.push_back(int(random() % 3));
        c.follow(text);
        if (i % 997) continue;
        Copies once;
        once.follow(text);
        int other[7];
        const int n = c.guess(1, 7, out), m = once.guess(1, 7, other);
        CHECK(!n || !m || (n == m && std::equal(out, out + n, other)));
        copied += n && m;
    }
    CHECK(copied > 0);
}
