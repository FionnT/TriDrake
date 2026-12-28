#include "base/cores.h"
#include "base/windows.h"
#include <algorithm>
#include <cstdlib>
#include <sstream>

namespace tridrake {

Cores Cores::sorted(const std::vector<std::pair<int, int>>& each) {
    constexpr size_t ENOUGH = 10, HELP = 4;
    int best = 0;
    for (const auto& [core, kind] : each) best = std::max(best, kind);
    std::vector<int> fast, slow;
    for (const auto& [core, kind] : each) (kind == best ? fast : slow).push_back(core);
    std::sort(fast.begin(), fast.end());
    std::sort(slow.begin(), slow.end());
    Cores c;
    c.engine = fast;
    const size_t help = fast.size() < ENOUGH && slow.size() > HELP ? HELP : 0;
    c.engine.insert(c.engine.end(), slow.begin(), slow.begin() + help);
    for (int core : fast) c.fast |= uint64_t(1) << core;
    for (size_t i = help; i < slow.size(); ++i) c.helpers |= uint64_t(1) << slow[i];
    if (!c.helpers) c.helpers = c.fast; // all cores are of one kind
    return c;
}

std::vector<int> Cores::list(const std::string& text) {
    std::vector<int> cores;
    std::stringstream parts(text);
    std::string p;
    while (std::getline(parts, p, ',')) {
        const auto dash = p.find('-');
        const int from = atoi(p.c_str()), to = dash == std::string::npos ? from : atoi(p.c_str() + dash + 1);
        for (int c = from; c <= to; ++c) cores.push_back(c);
    }
    return cores;
}

static std::vector<std::pair<int, int>> ask_windows() {
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<uint8_t> room(bytes);
    std::vector<std::pair<int, int>> each;
    if (bytes &&
        GetSystemCpuSetInformation((SYSTEM_CPU_SET_INFORMATION*) room.data(), bytes, &bytes, GetCurrentProcess(), 0))
        for (ULONG at = 0; at < bytes;) {
            const auto* s = (const SYSTEM_CPU_SET_INFORMATION*) (room.data() + at);
            if (s->Type == CpuSetInformation && s->CpuSet.Group == 0 && s->CpuSet.LogicalProcessorIndex < 64)
                each.push_back({s->CpuSet.LogicalProcessorIndex, s->CpuSet.EfficiencyClass});
            at += s->Size;
        }
    if (each.empty()) {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        for (int c = 0; c < (int) std::min<DWORD>(info.dwNumberOfProcessors, 64); ++c) each.push_back({c, 0});
    }
    return each;
}

const Cores& cores() {
    static const Cores c = Cores::sorted(ask_windows());
    return c;
}

} // namespace tridrake
