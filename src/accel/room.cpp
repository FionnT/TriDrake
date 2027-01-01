#include "accel/room.h"
#include "base/options.h"
#include "base/windows.h"
#include <algorithm>
#include <cstdio>
#include <dxgi.h>
#include <mutex>
#include <numeric>
#include <pdh.h>
#include <pdhmsg.h>
#include <string>
#include <vector>

namespace tridrake {

constexpr double GIB = 1073741824.;

std::atomic<double> graphics_room_taken{0};
std::atomic<bool> graphics_room_silent{false};

Ram ram() {
    static const std::string test = env("TRIDRAKE_TEST_RAM", "");
    Ram r = {};
    if (sscanf(test.c_str(), "%lf/%lf", &r.total, &r.free) == 2) return r;
    MEMORYSTATUSEX m = {};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return {m.ullTotalPhys / GIB, m.ullAvailPhys / GIB};
}

double ram_for_npu_alone(double gb) {
    return gb * 1e9 / GIB + 3.8;
}

SmallChoice choice_for_small(const Ram& ram, int layers, double takes) {
    constexpr double SMALL =
        40; // GiB in the computer. With more the GPU writes, even if that makes reading slower: it is quieter
    constexpr int FEW = 13; // measured with 32 GB and 80%: 9 layers read 628 tokens/s, the NPU alone 1,034
    constexpr double SPARE =
        2.3; // below 1.5 the NPU stops reading (Reader::min_free); the rest is for programs that are opened later
    if (ram.total >= SMALL || layers >= FEW) return SmallChoice::AS_ASKED;
    return ram.free >= takes + SPARE ? SmallChoice::NPU_ALONE : SmallChoice::NPU_AND_CPU;
}

// the limit as the GPU's driver reports it; the same number is in Task Manager. If it does not, Windows' own rule (room.h)
static double limit_gib() {
    double most = 0;
    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**) &factory))) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 about = {};
            if (SUCCEEDED(adapter->GetDesc1(&about)) && !(about.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                most = std::max(most, about.SharedSystemMemory / GIB);
            adapter->Release();
        }
        factory->Release();
    }
    const double all = ram().total;
    return most > 0 ? most : std::clamp(all - 16, all / 2, all * 0.8);
}

// GiB, or -1 if Windows does not say. The question stays open, because asking for the first time takes 100 ms.
static double used_gib() {
    static std::mutex one;
    static PDH_HQUERY query = nullptr;
    static PDH_HCOUNTER counter = nullptr;
    std::lock_guard<std::mutex> l(one);
    if (graphics_room_silent) return -1;
    auto ask = [] {
        if (!query && (PdhOpenQueryW(nullptr, 0, &query) ||
                       PdhAddEnglishCounterW(query, L"\\GPU Adapter Memory(*)\\Shared Usage", 0, &counter)))
            return -1.;
        if (PdhCollectQueryData(query)) return -1.;
        DWORD bytes = 0, count = 0;
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, nullptr);
        std::vector<uint64_t> memory(bytes / 8 + 1);
        auto* const each = (PDH_FMT_COUNTERVALUE_ITEM_W*) memory.data();
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, each) || !count) return -1.;
        double sum = 0;
        for (DWORD i = 0; i < count; ++i) {
            const DWORD status = each[i].FmtValue.CStatus;
            if (status != PDH_CSTATUS_VALID_DATA && status != PDH_CSTATUS_NEW_DATA) return -1.;
            sum += each[i].FmtValue.largeValue / GIB;
        }
        return sum;
    };
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (const double sum = ask(); sum >= 0) return sum;
        if (query) PdhCloseQuery(query); // with its counter; the next attempt begins afresh
        query = nullptr;
        counter = nullptr;
    }
    return -1;
}

static std::atomic<bool> has_answered{false};

Room graphics_room() {
    // It changes only with a restart of Windows. Tests: a computer with less memory
    static const double test = atof(env("TRIDRAKE_TEST_LIMIT", "0").c_str()), limit = test > 0 ? test : limit_gib();
    const double used = used_gib();
    if (used < 0) return {limit, 0, false};
    has_answered = true;
    return {limit, used, true};
}

bool graphics_room_is_unknown() {
    return !has_answered;
}

double room_for_model(double limit, bool together) {
    if (limit <= 0) limit = ram().total / 2; // Windows allows at least half of the memory
    return std::max(0., limit * GIB / 1e9 - (together ? 5.05 : 2.05));
}

bool graphics_room_is_gone(double left) {
    const Room room = graphics_room();
    return room.known ? room.used + graphics_room_taken > room.limit - left : !graphics_room_is_unknown();
}

// measured with contexts of 4K, 36K and 131K tokens and 4 to 16 layers
constexpr double WORKING = 0.5, GROWS = 0.28; // working memory of both, and how it grows with the cache
constexpr int WORTH_IT = 4;                   // fewer layers on the NPU do not pay

int layers_for_npu(double free, const std::vector<double>& weights, double cache, double more, int most,
                   int cpu_prefix) {
    constexpr double OTHER = 0.5; // the programs for writing, the draft model, the drivers
    constexpr double RESERVE = 1; // for windows and programs that are opened later
    free -=
        std::accumulate(weights.begin(), weights.end(), 0.) + cache * (1 + GROWS) + WORKING + OTHER + RESERVE + more;
    int n = 0;
    for (; n < most; ++n) {
        free -= (n < cpu_prefix ? 0. : weights[n]) + cache / N_LAYER;
        if (free < 0) break;
    }
    return n < std::max(WORTH_IT, cpu_prefix) ? 0 : n;
}

int layers_to_keep(double left, const std::vector<double>& held, double more, double reserve) {
    constexpr double LEAST = 0.6; // below 0.5 TriDrake leaves the GPU alone (Part::trouble)
    left -= more * (1 + GROWS);
    if (left + std::accumulate(held.begin(), held.end(), 0.) < LEAST) return -1;
    int n = (int) held.size();
    left -= reserve + n * more / N_LAYER;
    while (n && left < 0) left += held[--n] + more / N_LAYER;
    return n < WORTH_IT ? 0 : n;
}

// The first layers are the CPU's: it reads them, and the NPU has the others. Its working memory is the same as for the layers it would have had.
int layers_for_cpu(double free, const std::vector<double>& weights, double cache, double more, int most) {
    constexpr double OTHER = 0.5, RESERVE = 1; // as in layers_for_npu
    free -= cache * (1 + GROWS) + WORKING + OTHER + RESERVE + more;
    double held = std::accumulate(weights.begin(), weights.end(), 0.) + cache; // all layers on the NPU, as layers_for_npu counts them
    for (int k = 1; k <= most; ++k) {
        held -= weights[k - 1] + cache / N_LAYER;
        if (held <= free) return k;
    }
    return 0;
}

// ms, measured with Tiiny's version
constexpr double SHORTER = 600, GROW = 400; // another size of the cache
constexpr double TAKE = 1300,
                 GIVE =
                     1100; // the NPU takes a layer that the GPU has too, or lets go of it: the driver maps its memory
constexpr double OWN = 1150, BACK = 830; // the same for a layer that only one of them has, loading it included
constexpr int BEST_SPLIT = 27;           // see host.cpp

double reading_ms(int npu_layers, int from, int to) {
    // The GPU gets slower with the text, the NPU does not. They work at the same time, so the slower one counts.
    const double middle = (double(from) + to) / 2, gpu = (2.2 + 4.5e-6 * middle) * (N_LAYER - npu_layers) / N_LAYER;
    return (to - from) * std::max(gpu, 0.0295 * npu_layers);
}

Layout best_layout(const Reading& r, const std::vector<Step>& otherwise) {
    double as_it_is = 0;
    int read = r.from, had = r.now;
    for (const Step& s : otherwise) {
        const int end = std::clamp(s.rows, read, r.to);
        as_it_is += reading_ms(s.layers, read, end) + (s.layers < had ? GROW + GIVE * (had - s.layers) : 0);
        read = end;
        had = s.layers;
    }
    as_it_is += reading_ms(had, read, r.to);
    Layout best;
    double least = 0.95 * as_it_is; // a small gain is not worth it
    for (int total = BEST_SPLIT; total > WORTH_IT; --total) {
        // how many of them fit in twice
        double left = r.free - total * r.cache;
        int shared = 0;
        if (left < 0) continue;
        while (shared < std::min(r.now, total) && left >= r.layer) {
            left -= r.layer;
            ++shared;
        }
        if (shared == total) continue;
        const int apart = total - shared;
        const double change = SHORTER + GIVE * (r.now - shared) + (OWN + BACK) * apart,
                     ms = reading_ms(total, r.from, r.to) + change * change_costs;
        if (ms < least) {
            least = ms;
            best = {shared, total};
        }
    }
    return best;
}

int best_start(int tokens, const std::vector<Step>& steps, int now, const std::function<double(int layers)>& ms) {
    int best = 0;
    double most = 0;
    for (size_t first = 0; first < steps.size(); ++first) {
        if (steps[first].layers <= now) continue;
        double saved = 0;
        int read = 0, layers = now;
        size_t k = first;
        for (; k < steps.size() && read < tokens; ++k) {
            const int end = std::min(tokens, steps[k].rows);
            layers = steps[k].layers;
            saved += (end - read) * (ms(now) - ms(layers));
            read = end;
        }
        const bool all = read < tokens; // it ends as long as it is now
        if (all) layers = now;
        const double grows = GROW * double(k - first - 1 + all) + GIVE * std::max(0, steps[first].layers - layers);
        // Later texts gain from a shorter cache too, so making it shorter need not pay at once.
        const double gain = saved - grows - (SHORTER + TAKE * (steps[first].layers - now)) / 2;
        if (gain > most) {
            most = gain;
            best = steps[first].rows;
        }
    }
    return best;
}

} // namespace tridrake
