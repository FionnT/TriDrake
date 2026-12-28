#include "base/buffer.h"
#include "base/cores.h"
#include "base/file_pieces.h"
#include "base/wide.h"
#include "base/team.h"
#include "test.h"
#include <atomic>
#include <climits>
#include <filesystem>
#include <fstream>
#include <memory>

using namespace tridrake;

TEST(buffer_is_zero_and_can_be_reused) {
    Buffer<float> b;
    b.alloc(5000);
    CHECK(b[0] == 0 && b[4999] == 0);
    b[7] = 3;
    b.zero();
    CHECK(b[7] == 0);
    b.alloc(10);
    CHECK(b.n == 10 && b[7] == 0);
}

// every unit of every stage is done exactly once, and a stage starts only after the one before it has finished
TEST(team_does_every_unit_once_and_in_order) {
    constexpr int STAGES = 200;
    static std::atomic<int> count[STAGES][257];
    static std::atomic<int> finished, early;
    for (auto& s : count)
        for (auto& c : s) c = 0;
    finished = early = 0;
    auto team = std::make_unique<Team>();
    Team& t = *team;
    t.start({6, 7, 8, 9}, 1, [&](Me& me) {
        for (int s = 0; s < STAGES; ++s) {
            const int units = 1 + s * 37 % 257;
            t.stage(
                me, 0, units,
                [&](int u) {
                    ++count[s][u];
                    if (finished != s) ++early;
                },
                [&] { finished = s + 1; });
        }
    });
    t.run();
    t.idle();
    int wrong = 0;
    for (int s = 0; s < STAGES; ++s)
        for (int u = 0; u < 257; ++u) wrong += count[s][u] != (u < 1 + s * 37 % 257);
    CHECK(wrong == 0);
    CHECK(early == 0);
    CHECK(finished == STAGES);
    // a second pass after everybody slept
    Sleep(20);
    finished = 0;
    t.run();
    t.idle();
    CHECK(finished == STAGES && early == 0 && count[STAGES - 1][0] == 2);
}

TEST(cores_are_told_apart_by_their_kind) {
    auto chip = [](int slow, int fast) {
        std::vector<std::pair<int, int>> each;
        for (int c = 0; c < slow; ++c) each.push_back({c, 0});
        for (int c = 0; c < fast; ++c) each.push_back({slow + c, 1});
        return Cores::sorted(each);
    };
    const Cores extreme = chip(6, 12), elite = chip(6, 6), alike = chip(0, 12);
    CHECK(extreme.engine == Cores::list("6-17"));
    CHECK(extreme.helpers == 0x3f && extreme.fast == 0x3ffc0);
    CHECK(elite.engine == Cores::list("6-11,0-3")); // 6 fast cores do not use all of the memory's speed
    CHECK(elite.helpers == 0x30 && elite.fast == 0xfc0);
    CHECK(alike.engine == Cores::list("0-11"));
    CHECK(alike.helpers == 0xfff && alike.fast == 0xfff);
    CHECK(!cores().engine.empty() && cores().helpers && cores().fast);
}

TEST(pieces_of_a_file_arrive_where_they_belong) {
    const auto path =
        std::filesystem::temp_directory_path() / L"tridrake test \u00fc\u4e2d.bin"; // a name that is not ASCII
    std::vector<uint32_t> all(3 << 18);                                             // 3 MB
    for (size_t i = 0; i < all.size(); ++i) all[i] = uint32_t(i * 2654435761u);
    std::ofstream(path, std::ios::binary).write((const char*) all.data(), std::streamsize(all.size() * 4));
    {
        FilePieces f;
        CHECK(f.open(utf8(path.wstring())));
        std::vector<uint32_t> copy(all.size());
        CHECK(f.read(0, copy.size() * 4, copy.data()) && copy == all);
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        for (int k = 0; k < 4; ++k)
            threads.emplace_back([&, k] { // more pieces than can be under way at once
                std::vector<uint32_t> to(18 * 500);
                std::vector<FilePieces::Piece> p;
                for (size_t i = 0; i < 500; ++i)
                    p.push_back({(i * 7919 + k * 101) % (all.size() - 18) * 4, &to[i * 18], 72});
                wrong += !f.read(p.data(), p.size());
                for (size_t i = 0; i < 500; ++i) wrong += memcmp(&to[i * 18], &all[p[i].at / 4], 72) != 0;
            });
        for (auto& t : threads) t.join();
        CHECK(wrong == 0);
        CHECK(!f.read(all.size() * 4 - 8, 100, copy.data()));  // beyond the end
        CHECK(f.read(4, 8, copy.data()) && copy[0] == all[1]); // and it goes on after an error
    }
    std::filesystem::remove(path);
    CHECK(!FilePieces().open("Z:/there/is/none"));
}

// Whatever fails for a moment is read again. The other pieces of the batch do not matter.
TEST(pieces_that_fail_are_read_again) {
    const auto path = std::filesystem::temp_directory_path() / L"tridrake test again.bin";
    std::vector<uint32_t> all(1 << 16);
    for (size_t i = 0; i < all.size(); ++i) all[i] = uint32_t(i * 2654435761u);
    std::ofstream(path, std::ios::binary).write((const char*) all.data(), std::streamsize(all.size() * 4));
    {
        FilePieces f;
        CHECK(f.open(utf8(path.wstring())));
        std::vector<uint32_t> to(18 * 200);
        std::vector<FilePieces::Piece> p;
        for (size_t i = 0; i < 200; ++i) p.push_back({i * 1000, &to[i * 18], 72});
        auto read = [&](int fail) {
            std::fill(to.begin(), to.end(), 0);
            f.to_fail = fail;
            return f.read(p.data(), p.size());
        };
        auto right = [&] {
            for (size_t i = 0; i < 200; ++i)
                if (memcmp(&to[i * 18], &all[i * 250], 72)) return false;
            return true;
        };
        CHECK(read(1) && right());
        CHECK(read(100) && right());
        CHECK(!read(INT_MAX)); // it gives up
        CHECK(read(0) && right());
        p.resize(1);
        CHECK(read(3) && !memcmp(to.data(), all.data(), 72)); // the same piece three times
    }
    std::filesystem::remove(path);
}
