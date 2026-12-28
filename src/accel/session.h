// Access to a processor's library: a lock and, for the NPU, a heartbeat.
//
// GenieX's signed NPU library has one unlocked queue per device, shared by every backend and context in the process. Two threads in it at once
// crash the NPU, sometimes until Windows restarts. So every call to it, from anywhere, happens while holding a Session::Use.
// The GPU library is not made for two threads at once either.
//
// After 5.5 to 9 s without work the driver puts the NPU's memory mapping to sleep: a Windows thread then spins for up to 20 s, and a read
// that arrives meanwhile waits for it. So while the program is open and the NPU is idle, one tiny addition runs on it every few seconds.
#pragma once
#include "ggml-backend.h"
#include "ggml.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace tridrake {

class Session {
public:
    // holds the processor for the calling thread; may be nested
    class Use {
    public:
        explicit Use(Session& session);
        ~Use();
        Use(const Use&) = delete;
        Use& operator=(const Use&) = delete;

    private:
        Session& s;
    };

    ~Session() { stop(); }

    // For ggml's and llama.cpp's messages: errors go to stderr, and with TRIDRAKE_LOG=<file> everything goes to that file, for instance the
    // time of every operator with GGML_HEXAGON_PROFILE=1 (scripts/npuprofile.py sums them up).
    static void message(ggml_log_level level, const char* text, void*);
    // Prepares a small job on this device, and with idle_s > 0 the heartbeat: the job after every idle_s seconds without work. Returns an error
    // text, or nullptr.
    const char* start(ggml_backend_dev_t device, double idle_s);
    void stop();
    // For the end of the program: holds the processor for the calling thread and never gives it back. A thread that has itself called leave()
    // (base/leave.h) does nothing with it any more, so that one is not waited for.
    void keep();
    bool right(); // does the device solve that job correctly?

    std::atomic<bool> doubtful{
        false}; // memory was short, and the device has not shown yet that it still computes correctly
    std::atomic<bool> beating{true}; // tests may pause it
    std::atomic<int> beats{0};
    std::atomic<double> beat_ms{0}; // in all

private:
    bool beat();

    std::recursive_mutex busy;
    int depth = 0;                        // of nested Uses; `busy` protects it
    std::atomic<unsigned long> holder{0}; // the thread that has a Use
    std::atomic<double> used{0};          // when the device last finished something
    std::thread pulse;
    std::mutex stop_mutex;
    std::condition_variable stop_signal;
    bool stopping = false;
    ggml_backend_t backend = nullptr;
    ggml_context* tensors = nullptr;
    ggml_tensor *x = nullptr, *sum = nullptr;
    float last = 1; // so that an old result is not taken for a new one
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph* graph = nullptr;
};

} // namespace tridrake
