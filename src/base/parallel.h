// Large copies on several threads
#pragma once
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace tridrake {

// does every piece of the work once and returns when all are done
inline void in_parallel(const std::vector<std::function<void()>>& work) {
    std::atomic<size_t> at{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 6; ++k)
        th.emplace_back([&] {
            for (size_t i; (i = at++) < work.size();) work[i]();
        });
    for (auto& x : th) x.join();
}

} // namespace tridrake
