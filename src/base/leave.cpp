#include "base/leave.h"
#include "base/options.h"
#include "base/windows.h"
#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>
#include <string>
#include <thread>

namespace tridrake {
namespace {

std::mutex guard;
std::function<void()> before;           // guard protects it
std::atomic<unsigned long> leaver{0};   // the thread in leave()
std::atomic<unsigned long> clearing{0}; // the thread that runs `before`
constexpr double LONGEST = 400;         // seconds. The driver has needed up to two minutes

// Other threads may be computing with memory that is given back now. They must not end the process while the driver is at work, so they stop where they are.
LONG CALLBACK hold(EXCEPTION_POINTERS* e) {
    if (e->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && GetCurrentThreadId() != clearing)
        Sleep(INFINITE);
    return EXCEPTION_CONTINUE_SEARCH;
}

} // namespace

BeforeLeaving::BeforeLeaving(std::function<void()> first) {
    std::lock_guard<std::mutex> l(guard);
    before = std::move(first);
}

BeforeLeaving::~BeforeLeaving() {
    if (leaver) Sleep(INFINITE);
    std::lock_guard<std::mutex> l(guard);
    before = {};
}

unsigned long leaving_thread() {
    return leaver;
}

bool clear_up(double seconds) {
    std::function<void()> first;
    {
        std::lock_guard<std::mutex> l(guard);
        first = std::move(before);
        before = {};
    }
    if (!first) return true;
    const HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    auto work = [first = std::move(first), done] {
        clearing = GetCurrentThreadId();
        first();
        SetEvent(done);
    };
    try {
        std::thread(work).detach();
    } catch (const std::exception&) {
        work(); // no memory for a thread: then here, without a time limit
    }
    return WaitForSingleObject(done, DWORD(seconds * 1e3)) == WAIT_OBJECT_0;
}

void leave(int code) {
    unsigned long nobody = 0;
    if (!leaver.compare_exchange_strong(nobody, GetCurrentThreadId())) {
        if (nobody == GetCurrentThreadId()) ExitProcess((UINT) code); // even this has failed
        Sleep(INFINITE);                                              // another thread is at it
    }
    fflush(stdout);
    AddVectoredExceptionHandler(1, hold);
    if (!clear_up(LONGEST)) fputs("the NPU or GPU did not give back its memory in time\n", stderr);
    fflush(stdout);
    ExitProcess((UINT) code); // no destructors: other threads are still there
}

void leave_if_asked(const char* place) {
    if (env("TRIDRAKE_TEST_LEAVE", "") != place) return;
    fprintf(stderr, "leaving at \"%s\", for a test\n", place);
    leave(3);
}

void listen_for_stop(std::function<void()> then) {
    const std::wstring name = L"Local\\TriDrake stop " + std::to_wstring(GetCurrentProcessId());
    const HANDLE asked = CreateEventW(nullptr, TRUE, FALSE, name.c_str());
    if (!asked) return;
    std::thread([asked, then = std::move(then)] {
        if (WaitForSingleObject(asked, INFINITE) != WAIT_OBJECT_0) return;
        fputs("asked to end by another program\n", stderr);
        then();
    }).detach();
}

} // namespace tridrake
