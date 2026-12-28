#include "npu/borrow.h"
#include "base/windows.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace tridrake {
namespace {

constexpr int IMPORT = 256; // FASTRPC_ATTR_IMPORT_BUFFER in the remote.h of Qualcomm's SDK

// the driver's own functions
void* (*allocate)(int heap, uint32_t flags, size_t size);
void (*release)(void*);
int (*number_of)(void*);                                // rpcmem_to_fd
void (*tell)(void*, size_t size, int number, int what); // remote_register_buf_attr2; the number -1 takes it back

struct Piece {
    size_t size;
    int number;
};

std::mutex one;
std::map<void*, Piece> pieces;                           // that the library has now
thread_local std::pair<void*, size_t> offer{nullptr, 0}; // for its next allocation of just this size

void* our_allocate(int heap, uint32_t flags, size_t size) {
    // With its first buffer the library also makes one for itself, so the size decides which one is meant.
    if (!offer.first || size != offer.second) return allocate(heap, flags, size);
    void* const memory = std::exchange(offer, {nullptr, 0}).first;
    tell(memory, size, 0, IMPORT);
    const int number = number_of(memory);
    if (number <= 0) {
        fprintf(stderr, "NPU: the driver does not take memory of the GPU (%d)\n", number);
        return nullptr;
    }
    std::lock_guard<std::mutex> l(one);
    pieces[memory] = {size, number};
    return memory;
}

void our_release(void* p) {
    {
        std::lock_guard<std::mutex> l(one);
        if (const auto i = pieces.find(p); i != pieces.end()) {
            tell(p, i->second.size, -1, IMPORT);
            pieces.erase(i);
            return;
        }
    }
    release(p);
}

int our_number_of(void* p) {
    {
        std::lock_guard<std::mutex> l(one);
        if (const auto i = pieces.find(p); i != pieces.end()) return i->second.number;
    }
    return number_of(p);
}

FARPROC WINAPI our_lookup(HMODULE library, LPCSTR name) {
    const FARPROC f = GetProcAddress(library, name);
    if (!f || (uintptr_t) name < 65536) return f; // a number, not a name
    auto instead = [f](auto& theirs, auto ours) {
        theirs = (std::remove_reference_t<decltype(theirs)>) (void*) f;
        return (FARPROC) (void*) ours;
    };
    if (!strcmp(name, "rpcmem_alloc2")) {
        tell = (decltype(tell)) (void*) GetProcAddress(library, "remote_register_buf_attr2");
        return tell ? instead(allocate, our_allocate) : f;
    }
    if (!strcmp(name, "rpcmem_free")) return instead(release, our_release);
    if (!strcmp(name, "rpcmem_to_fd")) return instead(number_of, our_number_of);
    return f;
}

} // namespace

bool npu_borrows() {
    static const bool done = [] {
        const HMODULE library = LoadLibraryW(L"ggml-hexagon.dll");
        if (!library) return false;
        auto* const base = (uint8_t*) library;
        const auto* const headers = (const IMAGE_NT_HEADERS*) (base + ((const IMAGE_DOS_HEADER*) base)->e_lfanew);
        const auto& imports = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (!imports.VirtualAddress) return false;
        bool found = false;
        for (auto* from = (const IMAGE_IMPORT_DESCRIPTOR*) (base + imports.VirtualAddress); from->Name; ++from) {
            if (!from->OriginalFirstThunk) continue;
            auto* name = (const IMAGE_THUNK_DATA*) (base + from->OriginalFirstThunk);
            auto* entry = (IMAGE_THUNK_DATA*) (base + from->FirstThunk);
            for (; name->u1.AddressOfData; ++name, ++entry) {
                if (IMAGE_SNAP_BY_ORDINAL(name->u1.Ordinal)) continue;
                const auto* const said = (const IMAGE_IMPORT_BY_NAME*) (base + name->u1.AddressOfData);
                if (strcmp(said->Name, "GetProcAddress")) continue;
                DWORD before = 0;
                if (!VirtualProtect(&entry->u1.Function, sizeof entry->u1.Function, PAGE_READWRITE, &before)) continue;
                entry->u1.Function = (ULONGLONG) (void*) our_lookup;
                VirtualProtect(&entry->u1.Function, sizeof entry->u1.Function, before, &before);
                found = true;
            }
        }
        return found;
    }();
    return done;
}

ggml_backend_buffer_t npu_around(ggml_backend_buffer_type_t type, void* memory, size_t size, size_t behind) {
    if (!allocate || !release || !number_of) {
        fputs("NPU: the library was in use before it learned to borrow\n", stderr);
        return nullptr;
    }
    offer = {memory, size};
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(type, size - behind);
    offer = {nullptr, 0};
    if (!b || ggml_backend_buffer_get_base(b) == memory) return b;
    fputs("NPU: the library wants another amount of memory than expected\n", stderr);
    ggml_backend_buffer_free(b);
    return nullptr;
}

} // namespace tridrake
