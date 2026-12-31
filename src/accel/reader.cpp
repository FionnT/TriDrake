#include "accel/reader.h"
#include "base/awake.h"
#include "base/cores.h"
#include "base/leave.h"
#include <algorithm>

namespace tridrake {

bool Reader::fail(const char* s) {
    err = s;
    fprintf(stderr, "%s: %s\n", name, s);
    return false;
}

void Reader::failed_to_start(const char* s) {
    fail(s);
    stage = FAILED;
}

void Reader::start_up(std::function<void()> bring_up) {
    up = std::thread([this, bring_up = std::move(bring_up)] {
        up_id = GetCurrentThreadId();
        bring_up();
    });
}

bool Reader::wait() {
    // If the start-up itself has given up (base/leave.h), it never ends: another thread may stand in join() then, and this one must go on.
    if (up_id && up_id == leaving_thread()) return ready();
    std::lock_guard<std::mutex> l(joining);
    if (up.joinable()) up.join();
    return ready();
}

void Reader::halt() {
    halting = true;
    wait();
    session.keep();
}

void Reader::engine_works(bool yes) {
    if (up.joinable() && stage == STARTING)
        SetThreadAffinityMask(up.native_handle(), yes ? cores().helpers : cores().fast);
}

int Reader::known(const std::vector<int>& seen, const std::vector<int>& all, int overwritten_from) {
    const bool goes_on = seen.size() < all.size() && std::equal(seen.begin(), seen.end(), all.begin());
    return goes_on && overwritten_from >= (int) seen.size() ? (int) seen.size() : 0;
}

// free physical memory, in GiB: below Reader::min_free a batch must not start, and a text must not begin either
static double free_gib() {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof memory;
    GlobalMemoryStatusEx(&memory);
    return memory.ullAvailPhys / 1073741824.;
}

bool Reader::read(const std::vector<int>& all, int want) {
    stopped = false;
    if (!ready()) return false; // `err` says why
    if (broken) return fail("broken on purpose, for a test");
    Session::Use use(session);
    if (halting) return fail("the program ends");
    const Awake awake;
    const double t = now_ms();
    // Before any layer moves: a text begun under low memory would stop at its first batch anyway, with the layers already spread out.
    if (free_gib() < min_free) return fail("stopped reading: memory is running low");
    bool good = read_batches(all, want);
    if (!drain()) good = stopped = false;
    if (!good && !stopped) seen.clear(); // the state is somewhere behind it
    read_ms = now_ms() - t;
    return good;
}

bool Reader::read_batches(const std::vector<int>& all, int want) {
    const int n = (int) all.size();
    int i = known(all);
    if (!i) clear();
    if (!can_hold(n) || !spread(i, n)) return false;
    const double t = now_ms();
    featn = 0;
    for (auto& f : feat) f.clear();
    while (i < n) {
        if (halting || (stop && *stop)) { // the next read goes on from here
            seen.assign(all.begin(), all.begin() + i);
            featn = 0;
            if (user) user->wrote_from = INT_MAX;
            stopped = true;
            return false;
        }
        if (!room_to_read(i, n)) return false;
        const int k = std::min(batch, n - i); // after that, because without the NPU the batches are shorter
        const double free = free_gib();
        if (free < min_free) return fail("stopped reading: memory is running low");
        const int features = std::clamp(i + k - (n - want), 0, k);
        if (!step(all, i, k, features)) return false;
        if (getenv("TRIDRAKE_TRACE")) {
            SYSTEMTIME c;
            GetLocalTime(&c);
            fprintf(stderr, "  %02d:%02d:%02d %s batch of %d%s done at %.0f ms, %.1f GiB were free before it\n",
                    c.wHour, c.wMinute, c.wSecond, name, k, features ? " with features" : "", now_ms() - t, free);
        }
        featn += features;
        i += k;
        if (progress) progress(i);
    }
    seen = all;
    if (user) user->wrote_from = INT_MAX;
    return true;
}

void Reader::give_features(Drafter& d) const {
    if (!featn) return;
    const float* f[FEATURES];
    for (int l = 0; l < FEATURES; ++l) f[l] = feat[l].data();
    d.inject(f, (int) seen.size() - featn, featn, seen.data());
}

} // namespace tridrake
