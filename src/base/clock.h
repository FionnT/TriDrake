// The processor's own counter: cheap enough to read around every stage of a pass.
#pragma once
#include <cstdint>

namespace tridrake {

inline uint64_t ticks() {
    uint64_t v;
    asm volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

// milliseconds per tick
inline double tick_ms() {
    uint64_t f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return 1e3 / double(f);
}

inline double now_ms() {
    static const double k = tick_ms();
    return ticks() * k;
}

// For loops that wait: this time at most. In practice the instruction returns at once, 13 million times a second, so the loop is a spin wait. It takes
// a third less power than one with YieldProcessor() [measured on an efficiency core].
inline void rest_us(int us) {
    const uint64_t until = ticks() + uint64_t(us / 1e3 / tick_ms());
    asm volatile("wfet %0" ::"r"(until));
}

} // namespace tridrake
