// Reads pieces of a file into memory, many at the same time, with ordinary reads through Windows' file cache.
//
// The model files are also mapped into memory, which is handy for the few weights that the CPU uses where they lie. Large amounts and scattered rows are
// read with this instead. Until 25 December they came through the mapping too, ahead of time with PrefetchVirtualMemory, and were let go with
// VirtualUnlock. Windows crashed inside that call once (stop code 0x4E).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tridrake {

class FilePieces {
public:
    struct Piece {
        uint64_t at;
        void* to;
        uint32_t bytes;
    };

    FilePieces() = default;
    ~FilePieces();
    FilePieces(const FilePieces&) = delete;
    FilePieces& operator=(const FilePieces&) = delete;

    bool open(const std::string& path); // UTF-8

    // These return when everything is there. What fails is tried again for half a second; false if it still does. Any number of threads may call them.
    bool read(const Piece* pieces, size_t count) const;
    bool read(uint64_t at, size_t bytes, void* to) const;

    mutable std::atomic<int> to_fail{0}; // tests: so many tries to read a piece fail from now on

private:
    void* file = nullptr;
};

} // namespace tridrake
