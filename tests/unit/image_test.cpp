#include "base/base64.h"
#include "picture/eyes.h"
#include "test.h"
#include <algorithm>
#include <cstring>

using namespace tridrake;

// a BMP file: rows from the bottom up, blue first, padded to four bytes; with 32 bits the fourth byte is not used
static std::string bmp(int w, int h, const std::function<void(int x, int y, uint8_t* rgb)>& color) {
    const int row = (w * 3 + 3) / 4 * 4;
    std::string s(size_t(54 + row * h), 0);
    auto put = [&](int at, uint32_t v) {
        memcpy(&s[size_t(at)], &v, 4);
    };
    s[0] = 'B';
    s[1] = 'M';
    put(2, uint32_t(s.size()));
    put(10, 54);
    put(14, 40);
    put(18, uint32_t(w));
    put(22, uint32_t(h));
    put(26, 1 | 24 << 16);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t c[3];
            color(x, y, c);
            for (int k = 0; k < 3; ++k) s[size_t(54 + (h - 1 - y) * row + x * 3 + k)] = char(c[2 - k]);
        }
    return s;
}

TEST(base64_in_all_its_forms) {
    std::string s;
    CHECK(from_base64("SGVsbG8=", s) && s == "Hello");
    CHECK(from_base64("SGVsbG8", s) && s == "Hello");
    CHECK(from_base64("SGVs\r\nbG8h", s) && s == "Hello!");
    CHECK(from_base64("-_8", s) && s == "\xfb\xff" && from_base64("+/8=", s) && s == "\xfb\xff");
    CHECK(from_base64("", s) && s.empty());
    CHECK(!from_base64("SGV$", s) && !from_base64("SGVsb", s) && !from_base64("SG=Vs", s));
}

TEST(picture_files_become_pixels) {
    const std::string file = bmp(5, 3, [](int x, int y, uint8_t* c) {
        c[0] = uint8_t(x * 50);
        c[1] = uint8_t(y * 100);
        c[2] = 7;
    });
    Image i;
    CHECK(decode_image(file.data(), file.size(), i).empty());
    CHECK(i.w == 5 && i.h == 3 && i.rgb.size() == 45);
    CHECK(i.rgb[(1 * 5 + 3) * 3] == 150 && i.rgb[(1 * 5 + 3) * 3 + 1] == 100 && i.rgb[(1 * 5 + 3) * 3 + 2] == 7);
    CHECK(!decode_image("hello", 5, i).empty() && !decode_image("", 0, i).empty());
    CHECK(!decode_image(file.data(), 40, i).empty()); // cut off
    // two pixels, red and green; without its last block it is refused, although Windows would show it
    std::string png;
    CHECK(from_base64(
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DA8J8BAAf/Af8Bf4mnAAAAAElFTkSuQmCC", png));
    CHECK(decode_image(png.data(), png.size(), i).empty() && i.w == 2 && i.rgb[0] == 255 && i.rgb[4] == 255);
    CHECK(!decode_image(png.data(), png.size() - 12, i).empty());
}

TEST(picture_sizes_fit_the_model) {
    auto is = [](int w, int h, int most, int wide, int high) {
        int a, b;
        picture_size(w, h, most, a, b);
        return a == wide && b == high;
    };
    CHECK(is(640, 480, 2116, 20, 15) && is(900, 600, 2116, 28, 19) && is(1920, 360, 2116, 60, 11)); // as llama.cpp
    CHECK(is(100, 40, 2116, 5, 2) && is(1, 1, 2116, 3, 3));
    for (int w : {33, 500, 4000, 12000})
        for (int h : {20, 700, 3000, 9000})
            for (int most : {64, 256, 2116, 4096}) {
                int a, b;
                picture_size(w, h, most, a, b);
                CHECK(a > 0 && b > 0 && a * b <= most);
            }
}

TEST(scaling_keeps_what_is_even) {
    Image a{40, 30, std::vector<uint8_t>(40 * 30 * 3, 93)};
    for (auto [w, h] : {std::pair(64, 32), {32, 32}, {40, 64}, {17, 5}}) {
        const Image b = scaled(a, w, h);
        CHECK(b.w == w && b.h == h && b.rgb.size() == size_t(w) * h * 3);
        CHECK(std::all_of(b.rgb.begin(), b.rgb.end(), [](uint8_t v) { return v == 93; }));
    }
    for (int y = 0; y < 30; ++y)
        for (int x = 0; x < 40; ++x) a.rgb[size_t(y * 40 + x) * 3] = x < 20 ? 0 : 255;
    const Image b = scaled(a, 80, 60);
    CHECK(b.rgb[(30 * 80 + 10) * 3] == 0 && b.rgb[(30 * 80 + 70) * 3] == 255 && b.rgb[(30 * 80 + 10) * 3 + 1] == 93);
}

TEST(eyes_know_a_picture_again) {
    Pictures all;
    Eyes eyes(all, "no such file", [] { return Seat{}; });
    CHECK(!eyes.check().empty());
    const auto plain = [](uint8_t v) {
        return bmp(64, 64, [v](int, int, uint8_t* c) { c[0] = c[1] = c[2] = v; });
    };
    Eyes::Seen a, b, again, small;
    CHECK(eyes.look(plain(1), 4096, a).empty() && eyes.look(plain(2), 4096, b).empty());
    CHECK(eyes.look(plain(1), 4096, again).empty() && again.picture.first == a.picture.first);
    CHECK(a.picture.first != b.picture.first && a.pixels->w == a.picture.wide * PIECE_PIXELS);
    CHECK(eyes.look(plain(1), 8, small).empty() &&
          small.picture.first != a.picture.first); // another size is another picture
    CHECK(!eyes.look("no picture", 4096, b).empty());

    // what has vectors needs no encoder, and neither has what comes before
    std::vector<int> text{1, 2};
    for (int i = 0; i < a.picture.pieces(); ++i) text.push_back(a.picture.first + i);
    text.push_back(3);
    CHECK(eyes.see(text, (int) text.size() - 1).empty() && !eyes.encoded);
    CHECK(!eyes.see(text, 0).empty());
    all.add(a.picture.key, a.picture.wide, a.picture.high, std::vector<float>(size_t(a.picture.pieces()) * N_EMBD));
    CHECK(eyes.see(text, 0).empty());
}
