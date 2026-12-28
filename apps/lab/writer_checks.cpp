// The GPU's writer: its recurrence alone, without a model, and its accuracy over long texts
#include "base/options.h"
#include "gpu/device.h"
#include "gpu/programs.h"
#include "gpu/steps.h"
#include "npu_jobs.h"
#include <map>
#include <random>
#include <thread>

namespace tridrake::lab {

// The programs for the DeltaNet layers in writer.cl (units, recur, settle) on random numbers, in steps of 1 to 7 tokens and in mixed steps with wrong
// guesses behind the right ones. Results and final state must be the same bit for bit however the tokens are grouped, and close to the same computation
// in double precision. All layers get the same input, each in its own memory.
int recurrence() {
    constexpr int LAYERS = 30, TOKENS = 84, HEADS = 32, DIM = 128, CONV = 8192, GATES = 4096, MOST = GpuSteps::MOST,
                  GRID = GpuSteps::GRID;
    constexpr size_t STATE = size_t(HEADS) * DIM * DIM, KEPT = GpuSteps::KEPT, TERMS = GpuSteps::TERMS;
    const char* problem = "";
    const Device gpu = gpu_device(problem);
    if (!gpu.dev) return puts(problem), 1;
    Programs P;
    P.watch();
    const double t0 = now_ms();
    if (P.open(gpu.dev, {" -DDENSE=4 -DHEAD=4"}, "\nEXPERT_UP(4)\nEXPERT_DOWN(4)\n"))
        return printf("%s: %s\n", P.err, P.log.c_str()), 1;
    printf("GPU programs %s in %.2f s\n", P.kept ? "read from the last start's file" : "compiled", (now_ms() - t0) / 1e3);

    std::mt19937 random(7);
    std::normal_distribution<float> normal;
    auto numbers = [&](size_t n, float mean, float spread) {
        std::vector<float> v(n);
        for (float& x : v) x = mean + spread * normal(random);
        return v;
    };
    // of every token, and behind them as many wrong ones
    constexpr size_t WRONG = TOKENS + MOST;
    const auto all_y = numbers(2 * WRONG * CONV, 0, 0.3f), all_z = numbers(2 * WRONG * GATES, 0.5f, 0.1f),
               all_ba = numbers(2 * WRONG * 64, 0, 1), begin = numbers(STATE, 0, 0.05f);
    auto* now = P.take<int>(16);
    auto *state = P.take<float>(LAYERS * STATE), *ks = P.take<float>(LAYERS * KEPT * 16 * DIM),
         *ds = P.take<float>(LAYERS * KEPT * HEADS * DIM), *as = P.take<float>(LAYERS * KEPT * HEADS),
         *y = P.take<float>(MOST * CONV), *z = P.take<float>(MOST * GATES), *ba = P.take<float>(MOST * 64),
         *q = P.take<float>(MOST * 16 * DIM), *terms = P.take<float>(HEADS * MOST * TERMS),
         *bias = P.take<float>(HEADS), *rate = P.take<float>(HEADS), *nw = P.take<float>(DIM),
         *od = P.take<float>(MOST * 128), *os = P.take<float>(MOST * 128);
    auto* oq = P.take<uint32_t>(MOST * 128 * 8);
    if (P.err) return puts(P.err), 1;
    for (int h = 0; h < HEADS; ++h) {
        bias[h] = -3.0f + 0.1f * h;
        rate[h] = -1.0f - h % 16 * 0.2f;
    }
    for (int i = 0; i < DIM; ++i) nw[i] = 1.0f + 0.01f * i;
    Programs::Sequence steps[MOST + 1], settle;
    for (int l = 0; l < LAYERS; ++l) {
        float *s = state + l * STATE, *k = ks + l * KEPT * 16 * DIM, *d = ds + l * KEPT * HEADS * DIM,
              *a = as + l * KEPT * HEADS;
        for (int t = 1; t <= MOST; ++t) {
            P.add(steps[t], t, "units", 16, 0, y, now, ba, bias, rate, q, k, a, terms);
            P.add(steps[t], t, "recur", 128, 0, s, now, k, d, a, terms, q, y, z, nw, oq, od, os);
        }
        P.add(settle, 1, "settle", 512, 0, s, now, k, d, a);
    }
    if (P.err) return printf("%s: %s\n", P.err, P.log.c_str()), 1;

    // in double precision, one token after the other
    std::vector<double> S(begin.begin(), begin.end()), out(size_t(TOKENS) * HEADS * DIM);
    for (int t = 0; t < TOKENS; ++t)
        for (int h = 0; h < HEADS; ++h) {
            const float *query = &all_y[size_t(t) * CONV + h % 16 * DIM], *key = query + 2048,
                        *value = &all_y[size_t(t) * CONV + 4096 + h * DIM], *gate = &all_ba[size_t(t) * 64 + h];
            double qq = 1e-6, kk = 1e-6;
            for (int i = 0; i < DIM; ++i) {
                qq += double(query[i]) * query[i];
                kk += double(key[i]) * key[i];
            }
            const double beta = 1 / (1 + std::exp(-double(gate[0]))),
                         fade = std::exp(std::log1p(std::exp(double(gate[32]) + bias[h])) * rate[h]);
            for (int j = 0; j < DIM; ++j) {
                double *s = &S[(size_t(h) * DIM + j) * DIM], had = 0, o = 0;
                for (int i = 0; i < DIM; ++i) had += (s[i] *= fade) * key[i] / std::sqrt(kk);
                const double d = (value[j] - had) * beta;
                for (int i = 0; i < DIM; ++i) o += (s[i] += d * key[i] / std::sqrt(kk)) * query[i] / std::sqrt(qq);
                out[(size_t(t) * HEADS + h) * DIM + j] = o / std::sqrt(double(DIM));
            }
        }

    std::vector<uint32_t> first;
    int bad = 0;
    for (int way = 1; way <= MOST + 3; ++way) { // the last three: mixed steps
        for (int l = 0; l < LAYERS; ++l) memcpy(state + l * STATE, begin.data(), STATE * sizeof(float));
        std::mt19937 dice(way);
        std::vector<uint32_t> bits; // all results of every token, then the state
        std::map<int, std::pair<double, int>> times;
        double off = 0, size = 0;
        int held = 0;
        for (int n = 0; n < TOKENS;) {
            const int rows = way <= MOST ? std::min(way, TOKENS - n) : 1 + int(dice() % MOST),
                      right = std::min(way <= MOST ? rows : 1 + int(dice() % rows), TOKENS - n);
            for (int t = 0; t < rows; ++t) {
                const size_t from = n + t + (t < right ? 0 : WRONG);
                memcpy(y + t * CONV, &all_y[from * CONV], CONV * sizeof(float));
                memcpy(z + t * GATES, &all_z[from * GATES], GATES * sizeof(float));
                memcpy(ba + t * 64, &all_ba[from * 64], 64 * sizeof(float));
            }
            const int base = std::max(n / GRID - 1, 0) * GRID; // as GpuSteps::run
            now[0] = now[1] = n;
            now[2] = held < base;
            held = base;
            P.seen.clear();
            for (const auto& c : steps[rows]) P.start(c, c.groups);
            if (!P.finish() || P.err) return puts(P.err), 1;
            for (const auto& s : P.seen) times[rows].first += s.end - s.start;
            ++times[rows].second;
            for (int t = 0; t < right; ++t) {
                auto keep = [&](const auto* p, size_t count) {
                    bits.insert(bits.end(), (const uint32_t*) p, (const uint32_t*) p + count);
                };
                keep(oq + t * 128 * 8, 128 * 8);
                keep(od + t * 128, 128);
                keep(os + t * 128, 128);
                for (int g = 0; g < 128; ++g) { // the sums of squares: they are not rounded to 8 bits
                    double want = 0;
                    for (int i = 0; i < 32; ++i) want += std::pow(out[size_t(n + t) * HEADS * DIM + g * 32 + i], 2);
                    off += std::pow(os[t * 128 + g] - want, 2);
                    size += want * want;
                }
            }
            n += right;
        }
        now[0] = now[1] = TOKENS;
        now[2] = held;
        for (const auto& c : settle) P.start(c, c.groups);
        if (!P.finish() || P.err) return puts(P.err), 1;
        bits.insert(bits.end(), (const uint32_t*) state, (const uint32_t*) state + STATE);
        if (way == 1) first = bits;
        size_t other = 0;
        for (size_t i = 0; i < bits.size(); ++i) other += bits[i] != first[i];
        for (int l = 1; l < LAYERS; ++l) other += memcmp(state + l * STATE, state, STATE * sizeof(float)) != 0;
        double state_off = 0, state_size = 0;
        for (size_t i = 0; i < STATE; ++i) {
            state_off += std::pow(state[i] - S[i], 2);
            state_size += S[i] * S[i];
        }
        const double error = std::sqrt(off / size), state_error = std::sqrt(state_off / state_size);
        const bool good = !other && error < 1e-5 && state_error < 1e-5;
        bad += !good;
        printf("  %s: %zu of %zu numbers differ from steps of 1; error of the results %.1e, of the state %.1e: %s; ms "
               "for %d "
               "layers:",
               way <= MOST ? ("steps of " + std::to_string(way)).c_str() : "mixed, with wrong guesses", other,
               bits.size(), error, state_error, good ? "as expected" : "WRONG", LAYERS);
        for (const auto& [rows, t] : times) printf(" %d: %.2f", rows, t.first / t.second);
        puts("");
    }
    return bad;
}

// Whole texts token by token, the GPU in passes of `width`: perplexity against the CPU engine and against llama.cpp (.nll256 in the reference folder).
// A changed rounding moves the score of one token by about 0.2, so it takes thousands of them to see a change of 1%.
int npu_given(NpuBench b, const std::string& list, int width) {
    Engine& e = b.e;
    Writer* const gpu = e.writer;
    if (!gpu || width < 1 || width > gpu->most()) {
        puts("set TRIDRAKE_WRITE=gpu, and a number of tokens per pass that the writer can do");
        return 1;
    }
    std::vector<double> all[3];
    double ms = 0;
    int passes = 0;
    auto show = [](const std::vector<double>* d) {
        print_change(" GPU against CPU", d[0]);
        if (!d[1].empty()) print_change(", GPU against llama.cpp", d[1]);
        if (!d[2].empty()) print_change(", CPU against llama.cpp", d[2]);
        puts("");
    };
    for (const std::string& nm : split(list, ';')) {
        const auto t = load<int>(b.ref + "/" + nm + ".ids");
        auto stock = std::ifstream(b.ref + "/" + nm + ".nll256") ? load<float>(b.ref + "/" + nm + ".nll256") : std::vector<float>();
        const bool alone = stock.empty(); // no results of llama.cpp for this model: only against the CPU engine
        if (alone) stock.resize(t.size() - 1);
        const int n = (int) std::min(t.size() - 1, stock.size());
        std::vector<float> cpu(n), mine(n);
        b.r.clear();
        e.reset();
        e.writer = nullptr;
        score(e, t, 0, n, cpu.data());
        e.writer = gpu;
        b.r.clear();
        e.reset();
        e.capture = false;
        e.forward(t.data(), 1, 1, false); // the writer goes on from at least one token
        mine[0] = (float) nll_of(e.logits.p, t[1]);
        e.team.idle();
        if (!gpu->begin(e)) return 1;
        for (int i = 1; i < n; i += width, ++passes) {
            const int rows = std::min(width, n - i);
            // Teacher-forced stress test only. Reuse two thirds of future batches and
            // deliberately miss the rest. Never use this timing for generation speed.
            if (i + rows < n && pipeline_requested()) {
                const int more = std::min(width, n - i - rows);
                std::vector<int> forecast(t.begin() + i + rows, t.begin() + i + rows + more);
                if (passes % 3 == 2) forecast[0] = (forecast[0] + 1) % N_VOCAB;
                gpu->predict(forecast.data(), more);
            }
            const double t0 = now_ms();
            if (!gpu->pass(e, &t[i], rows)) return 1;
            ms += now_ms() - t0;
            std::vector<std::thread> scorers;
            for (int k = 0; k < rows; ++k)
                scorers.emplace_back([&, k] { mine[i + k] = (float) nll_of(gpu->scores(k), t[i + k + 1]); });
            for (auto& s : scorers) s.join();
            gpu->commit(e, rows);
        }
        if (!gpu->end(e)) return 1;
        std::vector<double> d[3];
        for (int i = 0; i < n; ++i) {
            d[0].push_back(double(mine[i]) - cpu[i]);
            if (alone) continue;
            d[1].push_back(double(mine[i]) - stock[i]);
            d[2].push_back(double(cpu[i]) - stock[i]);
        }
        printf("  %s, %d tokens:", nm.c_str(), n);
        show(d);
        for (int k = 0; k < 3; ++k) all[k].insert(all[k].end(), d[k].begin(), d[k].end());
    }
    if (all[0].empty()) return 1;
    printf("  all, %zu tokens in passes of %d, %.1f ms each:", all[0].size(), width, ms / passes);
    show(all);
    return 0;
}

} // namespace tridrake::lab
