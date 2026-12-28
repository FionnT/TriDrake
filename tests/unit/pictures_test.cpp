#include "model/pictures.h"
#include "ggml-cpu.h"
#include "math/rope.h"
#include "model/ngram.h"
#include "test.h"
#include <algorithm>
#include <array>

using namespace tridrake;

static std::vector<float> vectors(int pieces, float value) {
    std::vector<float> v(size_t(pieces) * N_EMBD, value);
    for (int i = 0; i < pieces; ++i) v[size_t(i) * N_EMBD] = float(i);
    return v;
}

// words, a picture, words
static std::vector<int> text_with(const Picture& p, int before, int after) {
    std::vector<int> t(before, 100);
    for (int i = 0; i < p.pieces(); ++i) t.push_back(p.first + i);
    t.insert(t.end(), after, 200);
    return t;
}

TEST(pictures_have_numbers_of_their_own) {
    Pictures all;
    const Picture a = all.add("a", 3, 2, vectors(6, 1)), b = all.add("b", 2, 2, vectors(4, 2));
    CHECK(is_piece(a.first) && b.first == a.first + 6);
    CHECK(all.add("a", 3, 2, {}).first == a.first);
    CHECK(all.of(a.first + 5).key == "a" && all.of(b.first).key == "b" && !all.of(b.first + 4).pieces());
    CHECK(!all.of(7).pieces());
    std::vector<float> v(N_EMBD);
    CHECK(all.copy(b.first + 3, v.data()) && v[0] == 3 && v[1] == 2);
    CHECK(!all.add("c", 65, 64, {}).pieces()); // more pieces than a picture can have
}

TEST(dropped_pictures_keep_their_numbers) {
    Pictures all;
    const Picture a = all.add("a", 2, 2, vectors(4, 1)), b = all.add("b", 2, 2, vectors(4, 2));
    Picture p;
    CHECK(all.find("a", p) && p.first == a.first); // now b has waited longer
    all.drop(4 * Pictures::PIECE_BYTES);
    std::vector<float> v(N_EMBD);
    CHECK(all.copy(a.first, v.data()) && !all.copy(b.first, v.data()));
    CHECK(!all.find("b", p) && all.of(b.first).pieces() == 4);
    CHECK(all.add("b", 2, 2, vectors(4, 5)).first == b.first && all.copy(b.first, v.data()) && v[1] == 5);
}

TEST(positions_go_on_behind_the_longer_side) {
    Pictures all;
    const Picture p = all.add("a", 3, 2, {});
    auto t = text_with(p, 4, 2);
    const auto more = text_with(all.add("b", 1, 5, {}), 0, 3);
    t.insert(t.end(), more.begin(), more.end());
    const Positions x(all, t.data(), (int) t.size());
    auto is = [&](int place, int time, int row, int column) {
        const Axes a = x.at(place);
        return a.time == time && a.row == row && a.column == column;
    };
    CHECK(is(3, 3, 3, 3) && is(4, 4, 4, 4) && is(6, 4, 4, 6) && is(7, 4, 5, 4) && is(9, 4, 5, 6));
    CHECK(is(10, 7, 7, 7) && is(11, 8, 8, 8)); // 4 + 3
    CHECK(is(12, 9, 9, 9) && is(16, 9, 13, 9) && is(17, 14, 14, 14) && is(100, 97, 97, 97));

    // told in passes of any size it is the same, and it can go back
    Positions y;
    for (int i = 0; i < (int) t.size(); i += 5) y.extend(all, &t[i], i, std::min(5, (int) t.size() - i));
    for (int i = 0; i < 30; ++i) CHECK(y.at(i).time == x.at(i).time && y.at(i).row == x.at(i).row);
    y.shorten(12);
    CHECK(y.at(12).time == 9 && y.at(13).time == 10 && !y.plain());
    y.shorten(4);
    CHECK(y.plain() && y.at(50).time == 50);
}

TEST(rotation_by_three_positions_is_ggmls) {
    ggml_cpu_init();
    constexpr int N = 6, WIDE = 128;
    const Axes at[N] = {{0, 0, 0}, {7, 7, 7}, {40, 43, 51}, {40, 59, 40}, {130000, 130063, 130001}, {9, 0, 0}};
    std::vector<uint8_t> memory(1 << 20);
    ggml_context* const c = ggml_init({memory.size(), memory.data(), false});
    ggml_tensor* const x = ggml_new_tensor_3d(c, GGML_TYPE_F32, WIDE, 1, N);
    ggml_tensor* const p = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * N);
    for (int i = 0; i < N * WIDE; ++i) ((float*) x->data)[i] = std::sin(1.7f * i);
    for (int i = 0; i < N; ++i) {
        int* const v = (int*) p->data + i;
        v[0] = v[3 * N] = at[i].time;
        v[N] = at[i].row;
        v[2 * N] = at[i].column;
    }
    int turns[4] = {11, 11, 10, 0};
    ggml_tensor* const y =
        ggml_rope_multi(c, x, p, nullptr, 64, turns, GGML_ROPE_TYPE_IMROPE, 1048576, 1e7f, 1, 0, 1, 32, 1);
    ggml_cgraph* const g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    CHECK(ggml_graph_compute_with_ctx(c, g, 1) == GGML_STATUS_SUCCESS);
    double worst = 0;
    for (int i = 0; i < N; ++i) {
        std::vector<float> v((float*) x->data + i * WIDE, (float*) x->data + (i + 1) * WIDE);
        Rope r;
        r.set(at[i]);
        r.apply(v.data());
        for (int k = 0; k < WIDE; ++k)
            worst = std::max(worst, std::fabs(double(v[k]) - ((float*) y->data)[i * WIDE + k]));
    }
    CHECK(worst < 1e-5);
    ggml_free(c);
}

TEST(ngram_layer_sees_the_placeholder) {
    Pictures all;
    const Picture p = all.add("a", 2, 1, {});
    const std::vector<int> pieces{5, p.first, p.first + 1, 6}, words{5, PICTURE_WORD, PICTURE_WORD, 6};
    for (int i = 0; i < 4; ++i) {
        std::array<int64_t, NGRAM_ROWS> a, b;
        ngram_ids([&](int k) { return pieces[k]; }, i, a.data());
        ngram_ids([&](int k) { return words[k]; }, i, b.data());
        CHECK(a == b);
    }
}
