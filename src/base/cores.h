// The processor's cores by kind, as Windows lists them. A Snapdragon X2 Elite Extreme has 6 efficiency cores (numbers 0 to 5) and 12 fast ones, the
// smaller X2 Elite 6 and 6.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tridrake {

struct Cores {
    // Those that the engine computes with. 12 fast ones are enough to use the memory; 6 are not, so 4 of the others help them.
    std::vector<int> engine;
    // for what goes on beside it, as masks for SetThreadAffinityMask: helpers use efficiency cores that the engine leaves alone
    uint64_t helpers = 0, fast = 0;

    // each: number of a core and its efficiency class; the fast ones have the highest
    static Cores sorted(const std::vector<std::pair<int, int>>& each);

    // "6-17" or "0,2,4-7"; the engine's
    static std::vector<int> list(const std::string& text);
};

const Cores& cores(); // of this computer

} // namespace tridrake
