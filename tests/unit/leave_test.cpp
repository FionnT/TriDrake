#include "accel/session.h"
#include "base/leave.h"
#include "base/windows.h"
#include "draft/drafter.h"
#include "test.h"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>

using namespace tridrake;

// what must happen before the end happens once, on another thread, and is waited for
TEST(leaving_waits_for_what_must_happen_first) {
    CHECK(clear_up(1)); // nobody has asked for anything
    std::atomic<int> times{0};
    std::atomic<unsigned long> thread{0};
    {
        const BeforeLeaving first([&] {
            Sleep(100);
            thread = GetCurrentThreadId();
            ++times;
        });
        CHECK(clear_up(10) && times == 1 && thread != GetCurrentThreadId());
        CHECK(clear_up(10) && times == 1); // not again
    }
    {
        const BeforeLeaving second([&] { ++times; });
    }
    CHECK(clear_up(1) && times == 1); // it is gone with its owner
}

TEST(leaving_does_not_wait_for_ever) {
    const HANDLE go_on = CreateEventW(nullptr, TRUE, FALSE, nullptr),
                 over = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    const BeforeLeaving slow([=] {
        WaitForSingleObject(go_on, INFINITE);
        SetEvent(over);
    });
    CHECK(!clear_up(0.1));
    SetEvent(go_on);
    CHECK(WaitForSingleObject(over, 10000) == WAIT_OBJECT_0);
}

// whoever ends the program waits for the work that is under way, and nobody begins any after that
TEST(the_end_waits_for_the_processor) {
    static Session session; // never unlocked
    std::atomic<bool> working{false}, done{false};
    std::thread work([&] {
        const Session::Use use(session), nested(session);
        working = true;
        Sleep(100);
        done = true;
    });
    while (!working) Sleep(1);
    session.keep();
    CHECK(done);
    work.join();
}

// a wrong draft file is found before anything else is opened
TEST(a_file_that_is_no_draft_model_is_refused) {
    const auto dir = std::filesystem::temp_directory_path();
    const std::string none = (dir / "tridrake-no-such-file.gguf").string(),
                      other = (dir / "tridrake-no-draft.gguf").string();
    CHECK(!Drafter::problem(none).empty());
    std::ofstream(other, std::ios::binary) << "this is a text";
    CHECK(!Drafter::problem(other).empty());
    // a GGUF file without any tensor: magic, version 3, no tensors, no keys
    {
        std::ofstream f(other, std::ios::binary);
        const uint32_t head[] = {0x46554747u, 3u};
        const uint64_t counts[] = {0, 0};
        f.write((const char*) head, sizeof head);
        f.write((const char*) counts, sizeof counts);
    }
    CHECK(Drafter::problem(other).find("draft model") != std::string::npos);
    std::filesystem::remove(other);
}
