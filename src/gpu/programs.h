// GPU programs of our own (writer.cl), next to those of ggml's library: compiling them, memory that both processors see, and starting them.
#pragma once
#include "ggml-backend.h"
#include "gpu/cl.h"
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tridrake {

class Programs {
public:
    static constexpr int MOST =
        7; // rows (tokens) that a program computes at once. There is a variant for every number up to this one.

    struct Image {
        cl::Handle memory;
        const void* base;
    };

    // memory that has been given back, and where the same contents are now
    struct Move {
        const uint8_t* was;
        size_t bytes;
        const uint8_t* now;
    };

    // Memory of a tensor that may lie elsewhere later, see moved()
    struct Movable {
        ggml_tensor* const* tensor;
    };

    // One program with its arguments, which hardly ever change. What does change from step to step lies in memory.
    struct Call {
        cl::Handle kernel;
        size_t groups, lanes; // workgroups, and lanes in each: 64 or 128
        int tag;              // for the user
        const char* name;
    };

    using Sequence = std::vector<Call>;

    ~Programs() { close(); }

    // Compiles writer.cl with these lines behind it, once for each of these sets of options; there are at most two. Returns an error text, or nullptr
    const char* open(ggml_backend_dev_t device, const std::vector<std::string>& options, const std::string& lines);
    int set = 0; // add() takes programs from this one
    // false: nobody knows whether the GPU has stopped. Then the memory stays, and Windows takes it back when the process ends.
    bool close();

    // zeros; nullptr and an error if there is no memory
    template <class T> T* take(size_t count) { return (T*) take_bytes(count * sizeof(T)); }

    // weights in the memory of ggml's library or of take(), 16 bytes per texel
    Image image(const void* base, size_t bytes);

    // Adds a program to a sequence: the variant for so many rows. Pointers must come from take() or from the library's shared memory.
    template <class... Args>
    void add(Sequence& to, int rows, const char* name, size_t groups, int tag, const Args&... args) {
        const cl::Handle k = kernel(rows, name);
        if (!k) return;
        uint32_t i = 0;
        cl::Int e = 0;
        auto set = [&](const auto& a) {
            using A = std::decay_t<decltype(a)>;
            if (e) return;
            if constexpr (std::is_same_v<A, Image>) {
                fixed.push_back({k, i, true, (const uint8_t*) a.base});
                e = f->clSetKernelArg(k, i++, sizeof(cl::Handle), &a.memory);
            } else if constexpr (std::is_same_v<A, Movable>) {
                movable.push_back({k, i, a});
                e = f->clSetKernelArgSVMPointer(k, i++, (*a.tensor)->data);
            } else if constexpr (std::is_pointer_v<A>) {
                fixed.push_back({k, i, false, (const uint8_t*) a});
                e = f->clSetKernelArgSVMPointer(k, i++, a);
            } else {
                static_assert(sizeof(A) == 4);
                e = f->clSetKernelArg(k, i++, 4, &a);
            }
        };
        (set(args), ...);
        if (e) fail("a program does not take its arguments", std::string(name) + ", argument " + std::to_string(i));
        to.push_back({k, groups, lanes_of(k), tag, name});
    }

    void moved(); // tells the programs where their movable tensors are now
    // The same for memory of image(): before it is given back, and when everything is there again. Programs that use it must not run in between.
    void forget(const void* base);
    void moved(const std::vector<Move>& moves);

    bool start(const Call& c, size_t groups); // false after any error, until drain()
    void hurry();                             // the GPU begins with what it has been given
    bool finish();
    // After an error: waits until the GPU has done all that it was given before. true: nothing runs any more, and it may get new work, unless its
    // programs do not know where the cache is. false: nobody knows whether it has stopped, so it may still write into memory that the CPU uses too.
    bool drain();

    void fail(const char* what, const std::string& where);

    const char* err = nullptr; // the first error
    std::string log;           // more about it
    bool kept = false;         // they did not have to be compiled
    int unfinished = 0;        // programs that the GPU may still be at

    // ---- tests
    // The program after so many others fails, as if the driver had refused it. lost: from then on the driver does not say either when the GPU is done.
    void break_after(int others, bool lost) {
        break_in = others;
        break_all = lost;
    }

    bool on_purpose = false; // that was the error

    // instead of open()
    void attach(const cl::Functions* functions, cl::Handle to, cl::Handle in = nullptr) {
        f = functions;
        queue = to;
        context = in;
    }

    // ----

    // Measurements: what the GPU did when, by its own clock. watch() before open(); then every finish() appends to `seen`.
    struct Seen {
        const char* name;
        double start, end; // ms
    };

    void watch() { watching = true; }

    std::vector<Seen> seen;

    // a program's private memory per lane in bytes, 0 if its registers are enough, and the largest workgroup it could have
    std::pair<size_t, size_t> needs(const Call& c) const;

private:
    bool breaks(const Call& c);
    int break_in = -1;
    bool break_all = false, lost = false;
    bool unbound = false; // some programs do not know where the cache is now
    bool watching = false;
    std::vector<std::pair<const char*, cl::Handle>> events;
    void* take_bytes(size_t bytes);
    void compile(int which, int rows, const std::string& options, const std::string& lines);
    static std::string options_for(int rows, const std::string& more); // for the compiler
    // The programs of the last start, see compiled.h. false: they have to be compiled
    bool load(const std::vector<std::vector<uint8_t>>& kept, const std::vector<std::string>& options);
    std::vector<std::vector<uint8_t>> compiled_code(size_t sets) const; // empty if the driver does not give it
    std::string about_device() const;
    cl::Handle kernel(int rows, const char* name);
    size_t lanes_of(cl::Handle kernel) const;

    const cl::Functions* f = nullptr;
    cl::Handle context = nullptr, device = nullptr, queue = nullptr, own_queue = nullptr;
    cl::Handle compiled[2][MOST + 1] = {};
    std::vector<cl::Handle> kernels;

    struct Place {
        cl::Handle kernel;
        uint32_t argument;
        Movable what;
    };

    // An argument that is an address, or an image of the memory there
    struct Fixed {
        cl::Handle kernel;
        uint32_t argument;
        bool image;
        const uint8_t* at;
    };

    std::vector<Fixed> fixed;

    std::vector<Place> movable;
    std::vector<void*> memory;

    struct Picture {
        cl::Handle image = nullptr, buffer = nullptr;
    };

    std::map<const void*, Picture> images; // by the memory's address
    void release(const Picture& p);
};

} // namespace tridrake
