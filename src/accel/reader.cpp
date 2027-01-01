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

const char* Reader::shortage(int, double more) {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return m.ullAvailPhys / 1073741824. < min_free + more ? "memory is running low" : nullptr;
}

bool Reader::read(const std::vector<int>& all, int want) {
    stopped = short_of_memory = false;
    if (!ready()) return false; // `err` says why
    if (broken) return fail("broken on purpose, for a test");
    Session::Use use(session);
    if (halting) return fail("the program ends");
    const Awake awake;
    const double t = now_ms();
    int good = read_batches(all, want);
    read_finished();
    if (!drain()) {
        good = -1;
        stopped = false;
    }
    if (good < 0)
        seen.clear();
    else { // the next read goes on from here
        seen.assign(all.begin(), all.begin() + good);
        if (user) user->wrote_from = INT_MAX;
    }
    read_ms = now_ms() - t;
    return good == (int) all.size();
}

int Reader::read_batches(const std::vector<int>& all, int want) {
    const int n = (int) all.size();
    int i = known(all);
    if (!i) clear();
    if (!can_hold(n)) return short_of_memory ? i : -1;
    if (!spread(i, n)) return -1;
    const double t = now_ms();
    featn = 0;
    for (auto& f : feat) f.clear();
    while (i < n) {
        if (halting || (stop && *stop)) {
            stopped = true;
            return i;
        }
        if (!room_to_read(i, n)) return short_of_memory ? i : -1;
        const int k = std::min(batch, n - i); // after that, because without the NPU the batches are shorter
        if (const char* s = Reader::shortage(n)) {
            short_of_memory = true;
            fail(s);
            return i;
        }
        const int features = std::clamp(i + k - (n - want), 0, k);
        if (!step(all, i, k, features)) return -1;
        if (getenv("TRIDRAKE_TRACE")) {
            SYSTEMTIME c;
            GetLocalTime(&c);
            MEMORYSTATUSEX m{};
            m.dwLength = sizeof m;
            GlobalMemoryStatusEx(&m);
            fprintf(stderr, "  %02d:%02d:%02d %s batch of %d%s done at %.0f ms, %.1f GiB are free\n", c.wHour,
                    c.wMinute, c.wSecond, name, k, features ? " with features" : "", now_ms() - t,
                    m.ullAvailPhys / 1073741824.);
        }
        featn += features;
        i += k;
        if (progress) progress(i);
    }
    return n;
}

void Reader::give_features(Drafter& d) const {
    if (!featn) return;
    const float* f[FEATURES];
    for (int l = 0; l < FEATURES; ++l) f[l] = feat[l].data();
    d.inject(f, (int) seen.size() - featn, featn, seen.data());
}

} // namespace tridrake
