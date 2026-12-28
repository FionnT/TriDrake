// Energy per CPU cluster, memory, chip and laptop from Windows' Energy Meter counters (picowatt-hours), plus average clock and hottest sensor.
#pragma once
#include "base/windows.h"
#include <algorithm>
#include <cstdio>
#include <pdh.h>
#include <string>
#include <vector>
#pragma comment(lib, "pdh.lib")

namespace tridrake::lab {

struct Meter {
    PDH_HQUERY q = nullptr;
    std::vector<PDH_HCOUNTER> e, f, t;
    double e0[7] = {}, j[7] = {}, sec = 0, ghz = 0, hot = 0;
    LARGE_INTEGER t0{}, fq{};

    Meter() {
        PdhOpenQueryA(nullptr, 0, &q);
        QueryPerformanceFrequency(&fq);
        auto add = [&](std::vector<PDH_HCOUNTER>& v, std::string p) {
            PDH_HCOUNTER c = nullptr;
            if (PdhAddEnglishCounterA(q, p.c_str(), 0, &c)) c = nullptr;
            v.push_back(c);
        };
        for (const char* n : {"CPU_CLUSTER_0", "CPU_CLUSTER_1", "CPU_CLUSTER_2", "MEMORY", "NPU", "SOC", "SYSTEM"})
            add(e, std::string("\\Energy Meter(") + n + ")\\Energy");
        for (int c = 6; c < 18; ++c) add(f, "\\Processor Information(0," + std::to_string(c) + ")\\Actual Frequency");
        for (const char* n : {"0", "1", "2", "3", "4", "5", "6", "11", "33", "99"})
            add(t, std::string("\\Thermal Zone Information(\\_SB.TZ") + n + ")\\High Precision Temperature");
        PdhCollectQueryData(q);
        Sleep(20);
    }

    static double raw(PDH_HCOUNTER c) {
        PDH_RAW_COUNTER r{};
        return c && !PdhGetRawCounterValue(c, nullptr, &r) ? double(r.FirstValue) : 0;
    }

    void begin() {
        PdhCollectQueryData(q);
        for (int i = 0; i < 7; ++i) e0[i] = raw(e[i]);
        QueryPerformanceCounter(&t0);
    }

    void end() {
        PdhCollectQueryData(q);
        LARGE_INTEGER t1;
        QueryPerformanceCounter(&t1);
        sec = double(t1.QuadPart - t0.QuadPart) / fq.QuadPart;
        for (int i = 0; i < 7; ++i) j[i] = (raw(e[i]) - e0[i]) * 3.6e-9;
        PDH_FMT_COUNTERVALUE v;
        double s = 0;
        int n = 0;
        for (auto c : f)
            if (c && !PdhGetFormattedCounterValue(c, PDH_FMT_DOUBLE, nullptr, &v) && v.doubleValue > 100) {
                s += v.doubleValue;
                ++n;
            }
        ghz = n ? s / n / 1e3 : 0;
        hot = 0;
        for (auto c : t) hot = std::max(hot, raw(c) / 10 - 273.15);
    }

    double cpu() const { return j[0] + j[1] + j[2]; }

    void print(double units, const char* unit) const {
        printf("      power W: CPU %.1f (efficiency %.1f, fast %.1f + %.1f), memory %.1f, NPU %.1f, chip %.1f, laptop "
               "%.1f | per %s: CPU %.2f J, chip %.2f J, laptop %.2f J | fast cores %.2f GHz, hottest %.0f C\n",
               cpu() / sec, j[0] / sec, j[1] / sec, j[2] / sec, j[3] / sec, j[4] / sec, j[5] / sec, j[6] / sec, unit,
               cpu() / units, j[5] / units, j[6] / units, ghz, hot);
    }
};

} // namespace tridrake::lab
