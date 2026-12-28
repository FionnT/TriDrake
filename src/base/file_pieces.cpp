#include "base/file_pieces.h"
#include "base/wide.h"
#include "base/windows.h"
#include <algorithm>

namespace tridrake {
namespace {

constexpr size_t AT_ONCE = 64; // reads that one thread has under way
constexpr size_t LARGE = 1 << 20;

// a thread's reads; the events live as long as the thread
struct Slots {
    OVERLAPPED o[AT_ONCE] = {};

    Slots() {
        for (OVERLAPPED& x : o) x.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }

    ~Slots() {
        for (OVERLAPPED& x : o) CloseHandle(x.hEvent);
    }
};

// Begins to read a piece. false: an error, and there is nothing to wait for.
bool begin(HANDLE file, const FilePieces::Piece& p, OVERLAPPED& o, std::atomic<int>& to_fail) {
    if (to_fail > 0 && to_fail-- > 0) {
        SetLastError(ERROR_READ_FAULT);
        return false;
    }
    o.Internal = o.InternalHigh = 0;
    o.Offset = DWORD(p.at);
    o.OffsetHigh = DWORD(p.at >> 32);
    return ReadFile(file, p.to, p.bytes, nullptr, &o) || GetLastError() == ERROR_IO_PENDING;
}

// An SSD that stumbles, or Windows without memory for a moment, should not cost an answer.
bool read_again(HANDLE file, const FilePieces::Piece& p, OVERLAPPED& o, std::atomic<int>& to_fail) {
    for (const DWORD wait : {0, 10, 100, 400}) {
        Sleep(wait);
        DWORD n = 0;
        if (begin(file, p, o, to_fail) && GetOverlappedResult(file, &o, &n, TRUE))
            return n == p.bytes; // if not, the file ends here, and no further try changes that
        if (GetLastError() == ERROR_HANDLE_EOF) break;
    }
    return false;
}

} // namespace

FilePieces::~FilePieces() {
    if (file) CloseHandle(file);
}

bool FilePieces::open(const std::string& path) {
    const HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    file = h;
    return true;
}

bool FilePieces::read(const Piece* p, size_t count) const {
    static thread_local Slots slots;
    std::vector<size_t> failed;
    size_t begun = 0;
    // the oldest one makes room for the next
    for (size_t done = 0; done < count; ++done) {
        for (; begun < count && begun < done + AT_ONCE; ++begun) {
            OVERLAPPED& o = slots.o[begun % AT_ONCE];
            if (!begin(file, p[begun], o, to_fail)) o.Internal = 1; // nothing to wait for
        }
        OVERLAPPED& o = slots.o[done % AT_ONCE];
        DWORD n = 0;
        if (o.Internal == 1 || !GetOverlappedResult(file, &o, &n, TRUE) || n != p[done].bytes) failed.push_back(done);
    }
    return std::all_of(failed.begin(), failed.end(),
                       [&](size_t i) { return read_again(file, p[i], slots.o[0], to_fail); });
}

bool FilePieces::read(uint64_t at, size_t bytes, void* to) const {
    std::vector<Piece> pieces;
    for (size_t i = 0; i < bytes; i += LARGE)
        pieces.push_back({at + i, (uint8_t*) to + i, (uint32_t) std::min(LARGE, bytes - i)});
    return read(pieces.data(), pieces.size());
}

} // namespace tridrake
