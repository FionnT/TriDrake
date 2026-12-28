#include "accel/session.h"
#include "accel/room.h"
#include "base/clock.h"
#include "base/leave.h"
#include "base/options.h"
#include "base/windows.h"
#include "ggml-alloc.h"
#include <chrono>
#include <cstdlib>
#include <vector>

namespace tridrake {

Session::Use::Use(Session& session) : s(session) {
    s.busy.lock();
    if (!s.depth++) s.holder = GetCurrentThreadId();
}

Session::Use::~Use() {
    s.used = now_ms();
    if (!--s.depth) s.holder = 0;
    s.busy.unlock();
}

void Session::keep() {
    while (!busy.try_lock()) {
        if (holder && holder == leaving_thread()) return;
        Sleep(5);
    }
}

void Session::message(ggml_log_level level, const char* text, void*) {
    static FILE* const file = [] {
        const std::string path = env("TRIDRAKE_LOG", "");
        return path.empty() ? nullptr : fopen(path.c_str(), "w");
    }();
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    if (file) fputs(text, file);
}

bool Session::beat() {
    const double t = now_ms();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(backend);
    used = now_ms();
    ++beats;
    beat_ms = beat_ms + (now_ms() - t);
    return true;
}

bool Session::right() {
    Use use(*this);
    if (!sum) return false;
    constexpr int N = 1024;
    std::vector<float> v(N), w(N);
    last = last < 1000 ? last + 1.5f : 1;
    for (int i = 0; i < N; ++i) v[i] = last + i;
    ggml_backend_tensor_set(x, v.data(), 0, N * sizeof(float));
    if (!beat()) return false;
    ggml_backend_tensor_get(sum, w.data(), 0, N * sizeof(float));
    for (int i = 0; i < N; ++i)
        if (w[i] != 2 * v[i]) return false;
    return true;
}

const char* Session::start(ggml_backend_dev_t device, double idle_s) {
    Use use(*this);
    backend = ggml_backend_dev_init(device, nullptr);
    if (!backend) return "no backend for the heartbeat";
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    tensors = ggml_init(ip);
    x = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 1024);
    sum = ggml_add(tensors, x, x);
    graph = ggml_new_graph(tensors);
    ggml_build_forward_expand(graph, sum);
    buffer = ggml_backend_alloc_ctx_tensors(tensors, backend);
    if (!buffer) return "no memory for the heartbeat";
    if (!right()) return "the heartbeat gave a wrong sum";
    if (idle_s <= 0) return nullptr;
    pulse = std::thread([this, idle_s] {
        std::unique_lock<std::mutex> l(stop_mutex);
        while (!stop_signal.wait_for(l, std::chrono::milliseconds(500), [&] { return stopping; }))
            if (beating && now_ms() - used > idle_s * 1e3 && !graphics_room_is_gone(0.2) && busy.try_lock()) {
                beat();
                busy.unlock();
            }
    });
    return nullptr;
}

void Session::stop() {
    if (pulse.joinable()) {
        {
            std::lock_guard<std::mutex> l(stop_mutex);
            stopping = true;
        }
        stop_signal.notify_all();
        pulse.join();
    }
    if (buffer) ggml_backend_buffer_free(buffer);
    if (tensors) ggml_free(tensors);
    if (backend) ggml_backend_free(backend);
    buffer = nullptr;
    tensors = nullptr;
    x = sum = nullptr;
    backend = nullptr;
}

} // namespace tridrake
