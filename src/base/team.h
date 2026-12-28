// Thread team: every thread runs the same program, a sequence of stages. A stage is n units of work.
// Each thread owns a contiguous range of the units and claims them from its own cache line, then helps the others: no shared counter, long sequential reads.
// The thread that finishes the last unit runs the serial tail (`post`) and opens the next stage. Waiters stay awake for up to 1 ms, then sleep.
#pragma once
#include "base/clock.h"
#include "base/windows.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#pragma comment(lib, "synchronization.lib")

namespace tridrake {

// what each thread carries through a pass
struct Me {
    int t = 0;
    uint32_t s = 1;
    uint64_t busy = 0;
    float best[32];
    int arg[32];
    uint32_t stamp = 0;
};

struct Team {
    static constexpr int MAXT = 18, TAGS = 24;

    struct alignas(64) Claim {
        std::atomic<uint64_t> w{0};
    };

    int T = 0, spin = 400000, qos = 1;
    Claim claim[MAXT];
    alignas(64) std::atomic<uint32_t> cur{1};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<int> sleepers{0};
    alignas(64) std::atomic<uint32_t> job{0};
    alignas(64) std::atomic<int> left{0};
    std::atomic<bool> quit{false};
    uint64_t last = 0, tm[TAGS] = {};
    std::vector<int> cores;
    std::vector<std::thread> th;
    Me me[MAXT];
    std::function<void(Me&)> fn;

    static void setup(int core, int qos) {
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << core);
        THREAD_POWER_THROTTLING_STATE t = {};
        t.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask = qos == 2 ? THREAD_POWER_THROTTLING_EXECUTION_SPEED : 0;
        SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof t);
    }

    void start(std::vector<int> c, int q, std::function<void(Me&)> f) {
        cores = std::move(c);
        T = (int) cores.size();
        qos = q;
        fn = std::move(f);
        for (int t = 0; t < T; ++t) me[t].t = t;
        setup(cores[0], qos);
        for (int t = 1; t < T; ++t)
            th.emplace_back([this, t] {
                setup(cores[t], qos);
                uint32_t seen = 0;
                for (;;) {
                    wait_change(job, seen);
                    if (quit) return;
                    ++seen;
                    fn(me[t]);
                    if (left.fetch_sub(1, std::memory_order_acq_rel) == 1 && !spin) WakeByAddressAll(&left);
                }
            });
    }

    ~Team() {
        quit = true;
        job.fetch_add(1);
        WakeByAddressAll(&job);
        for (auto& t : th) t.join();
    }

    template <class V> void wait_change(std::atomic<V>& a, V seen) { wait_change(a, seen, sleepers); }

    // until a != seen
    template <class V> void wait_change(std::atomic<V>& a, V seen, std::atomic<int>& asleep) {
        int k = 0;
        while (a.load(std::memory_order_acquire) == seen) {
            if (++k < spin)
                YieldProcessor();
            else {
                asleep.fetch_add(1, std::memory_order_seq_cst);
                V old = a.load(std::memory_order_seq_cst);
                if (old == seen) WaitOnAddress(&a, &old, sizeof old, INFINITE);
                asleep.fetch_sub(1, std::memory_order_seq_cst);
            }
        }
    }

    void idle() {
        while (int count = left.load(std::memory_order_acquire)) {
            if (!spin)
                WaitOnAddress(&left, &count, sizeof count, INFINITE);
            else
                YieldProcessor();
        }
    } // the last pass has been left by every thread

    void run() {
        idle();
        left.store(T - 1, std::memory_order_relaxed);
        last = ticks();
        job.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst)) WakeByAddressAll(&job);
        fn(me[0]);
    }

    // next unit of thread v's range in stage s, or -1. A range is set up by whoever touches it first.
    int take(int v, uint32_t s, int n) {
        uint64_t w = claim[v].w.load(std::memory_order_relaxed);
        for (;;) {
            const int32_t age = int32_t(uint32_t(w >> 32) - s);
            uint32_t nx, en;
            if (age == 0) {
                nx = uint32_t(w >> 16) & 0xffff;
                en = uint32_t(w) & 0xffff;
            } else if (age < 0) {
                nx = uint32_t(int64_t(n) * v / T);
                en = uint32_t(int64_t(n) * (v + 1) / T);
            } else
                return -1;
            if (nx >= en) return -1;
            if (claim[v].w.compare_exchange_weak(w, uint64_t(s) << 32 | uint64_t(nx + 1) << 16 | en,
                                                 std::memory_order_acq_rel, std::memory_order_relaxed))
                return (int) nx;
        }
    }

    // n < 65536
    template <class B, class P> void stage(Me& m, int tag, int n, B&& body, P&& post) {
        const uint32_t s = m.s++;
        if (cur.load(std::memory_order_acquire) == s) {
            const uint64_t t0 = ticks();
            int mine = 0;
            for (int k = 0; k < T; ++k) {
                const int v = (m.t + k) % T;
                for (int i; (i = take(v, s, n)) >= 0; ++mine) body(i);
            }
            m.busy += ticks() - t0;
            if (mine && done.fetch_add(mine, std::memory_order_acq_rel) + mine == n) {
                done.store(0, std::memory_order_relaxed);
                post();
                const uint64_t now = ticks();
                tm[tag] += now - last;
                last = now;
                cur.store(s + 1, std::memory_order_seq_cst);
                if (sleepers.load(std::memory_order_seq_cst)) WakeByAddressAll(&cur);
                return;
            }
        }
        wait_change(cur, s);
    }
};

} // namespace tridrake
