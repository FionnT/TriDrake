// While every core of the CPU sleeps, the GPU and the NPU get less from the memory: the GPU reads 85 to 99 GB/s instead of 127, writes 15 to 20% slower, and
// NPU and GPU together read a prompt 20% slower. Probably the chip lowers the memory's clock. One efficiency core that stays busy prevents that. This is a
// spin wait, for 1.2 W on that core, and it lasts only as long as the NPU or the GPU works for TriDrake. docs/GPU.md
#pragma once
#include "base/clock.h"
#include "base/cores.h"
#include "base/options.h"
#include "base/windows.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace tridrake {

// As long as one of these exists, a core stays awake. TRIDRAKE_AWAKE=0 switches it off, to compare.
class Awake {
public:
    Awake() {
        if (users().fetch_add(1) == 0) users().notify_one();
    }

    ~Awake() { users().fetch_sub(1); }

    Awake(const Awake&) = delete;
    Awake& operator=(const Awake&) = delete;

private:
    static std::atomic<int>& users() {
        static std::atomic<int>& n = []() -> std::atomic<int>& {
            auto* const n = new std::atomic<int>(0); // the thread lives as long as the program
            const char* const e = getenv("TRIDRAKE_AWAKE");
            if (pipeline_requested() || (e && !strcmp(e, "0"))) return *n;
            std::thread([n] {
                SetThreadAffinityMask(GetCurrentThread(), cores().helpers);
                for (;;) {
                    n->wait(0); // asleep
                    while (n->load(std::memory_order_relaxed) > 0) rest_us(50);
                }
            }).detach();
            return *n;
        }();
        return n;
    }
};

} // namespace tridrake
