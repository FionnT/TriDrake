// A large zero-filled buffer straight from Windows. Pages take no memory until they are touched.
#pragma once
#include "base/leave.h"
#include "base/windows.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace tridrake {

template <class T> struct Buffer {
    T* p = nullptr;
    size_t n = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    ~Buffer() { release(); }

    void alloc(size_t count) {
        release();
        n = count;
        p = (T*) VirtualAlloc(nullptr, count * sizeof(T) + 64, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) {
            fprintf(stderr, "out of memory (%.0f MB)\n", count * sizeof(T) / 1e6);
            leave(3);
        }
    }

    void release() {
        if (p) VirtualFree(p, 0, MEM_RELEASE);
        p = nullptr;
        n = 0;
    }

    T* operator+(size_t i) const { return p + i; }

    T& operator[](size_t i) const { return p[i]; }

    void zero() { memset(p, 0, n * sizeof(T)); }
};

} // namespace tridrake
