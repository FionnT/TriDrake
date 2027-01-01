// The memory that NPU and GPU may use together, and how many layers the NPU can read if the GPU must hold all of them, because it is to write.
//
// Windows lets them use only a part of the RAM, "shared graphics memory": RAM - 16 GB, but at least half of it and at most 80%. What both use
// counts twice, though it is in RAM once. Once the limit is reached, the GPU computes nonsense without any error until the program ends, and calls to
// the NPU fail (docs/GPU.md). So TriDrake has to stay below it.
#pragma once
#include "model/spec.h"
#include <atomic>
#include <functional>
#include <vector>

namespace tridrake {

struct Room {
    double limit = 0, used = 0; // GiB; used by all programs together
    bool known = true;          // false: Windows does not say how much is in use, and `used` is 0
};

Room graphics_room();

struct Ram {
    double total, free; // GiB
};

Ram ram(); // TRIDRAKE_TEST_RAM=31.6/26 (total/free) imitates another computer where it is decided who reads

// Who reads if nobody has asked for a mode and the GPU could write? On a computer with 32 GB whose limit has been raised (scripts/graphics-memory.ps1) the
// GPU would leave the NPU only a few layers. Then the NPU alone is faster, and the CPU writes, as it does there without the raised limit.
// layers: that the NPU would get beside a GPU that writes. takes: GiB of RAM for the NPU alone
enum class SmallChoice { AS_ASKED, NPU_ALONE, NPU_AND_CPU };
SmallChoice choice_for_small(const Ram& ram, int layers, double takes);

// GiB of RAM for the NPU alone with weights and cache of so many GB, the draft model included [measured: 22.2 with 16K tokens, 23.5 with 128K]
double ram_for_npu_alone(double gb);

// GB that weights and cache can take with a limit of so many GiB, on the NPU or the GPU alone or on both together. The rest is working memory: what was
// measured with a limit of 31.62 GiB and the longest contexts tested, 512K tokens alone and 256K together.
double room_for_model(double limit, bool together);

// Is less than this left, because other programs have taken it? Windows pushes memory out, so its count hardly goes beyond the limit.
// Also true if Windows has said how much is in use and suddenly does not any more: then nobody knows.
bool graphics_room_is_gone(double left);

// Has Windows never said it? Its performance counters can be switched off or damaged. Then only the GPU's own answers tell whether it still computes
// correctly (Part::trouble), and TriDrake counts its own memory and assumes this much for the other programs.
bool graphics_room_is_unknown();
constexpr double OTHERS_USE = 2; // GiB; usual is 0.5 to 1

extern std::atomic<double> graphics_room_taken; // tests: GiB that other programs seem to use
extern std::atomic<bool> graphics_room_silent;  // tests: Windows does not answer

// Layers from the first one on, at most `most`; 0 if there is room for so few that it does not pay.
// All in GiB. free: what this program can have. weights: of every layer. cache: keys and values of all layers. more: anything else on the GPU
// cpu_prefix layers have NPU weights only. Their cache still counts on both processors.
int layers_for_npu(double free, const std::vector<double>& weights, double cache, double more, int most,
                   int cpu_prefix = 0);

// The same when the cache grows by `more` GiB later: how many of the layers that the NPU has it can keep so that `reserve` stays free. -1: there
// is no room for a longer cache even without the NPU. For a shorter cache `more` is negative. All in GiB. left: what is free now. held: what each of the NPU's layers gives back
int layers_to_keep(double left, const std::vector<double>& held, double more, double reserve);

// A model that is a little too large for the NPU and the GPU together (--stream): how many layers the CPU must read itself so that the rest
// fits, at most `most`; 0 if even that does not. The NPU reads the layers from there on, and the CPU those before. All in GiB: free is what this
// program can have, weights of every layer, cache the keys and values of all layers, more anything else on the NPU.
int layers_for_cpu(double free, const std::vector<double>& weights, double cache, double more, int most);

// A cache that grows step by step while a text is read, and the layers that the NPU has at each of these sizes, the smallest size first
struct Step {
    int rows, layers;
};

// Reading a long text with a GPU that is to write afterwards. The GPU needs all layers only while it writes, so for the reading the NPU can have the
// layers [shared, total) for itself. They count once then, and there is room for more of them on the NPU. But changing takes time, before and after.
struct Reading {
    int from, to; // tokens of the text that are to be read
    double free;  // GiB of graphics memory that would be free with the cache for the whole text and no layer on the NPU
    double layer, cache; // GiB: the weights of a layer, and its part of that cache
    int now;             // layers that the NPU has
};

struct Layout {
    int shared = 0, total = 0; // total 0: leave everything as it is
};

inline double change_costs = 1; // tests: 0 makes every change worth its time

// otherwise: what would happen without a change
Layout best_layout(const Reading& r, const std::vector<Step>& otherwise);

// ms to read tokens [from, to) with so many layers on the NPU: measured on an X2 Elite Extreme with Tiiny's version
double reading_ms(int npu_layers, int from, int to);

// Before a text of so many tokens is read from its beginning: at which of these steps should the cache begin, if it is longer than all of them now and
// the NPU has `now` layers? 0: it does not pay to make it shorter. ms: what reading a token takes with so many layers
int best_start(int tokens, const std::vector<Step>& steps, int now, const std::function<double(int layers)>& ms);

} // namespace tridrake
