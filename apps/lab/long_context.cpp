// Long texts: scores, speed, the next message, and room for a large cache in NPU memory
#include "accel/graph_reader.h"
#include "base/options.h"
#include "common.h"
#include "npu/device.h"
#include "meter.h"
#include "npu_jobs.h"
#include "ggml-alloc.h"
#include "run/place.h"
#include "run/saved.h"
#include <random>
#include <thread>

namespace tridrake::lab {

// What the CPU makes of long texts, for npu_long to compare with. It rests 4 s after every 2,048 tokens, because minutes of full load heat the
// laptop. The state at the last split is saved next to the texts (<name>.tridrake), and a later run with further splits goes on from there:
// delete that file after changing the engine's arithmetic.
int longref(Bench b, const std::string& list) {
    Engine& e = b.e;
    const std::string& ref = b.ref;
    for (const std::string& it : split(list, ';')) {
        const auto c = it.find(':');
        const std::string nm = it.substr(0, c);
        auto t = load<int>(ref + "/" + nm + ".ids");
        double t0 = now_ms();
        e.reset();
        const std::string saved = ref + "/" + nm + ".tridrake";
        if (std::ifstream(saved, std::ios::binary))
            if (const std::string s = load_conversation(saved, e, nullptr); !s.empty())
                printf("%s: starting again: %s\n", nm.c_str(), s.c_str());
        int at = e.n;
        if (at >= (int) t.size() || !std::equal(e.history.begin(), e.history.end(), t.begin())) return 1;
        if (at) printf("%s: going on from the %d tokens read before\n", nm.c_str(), at);
        e.capture = false;
        Meter meter;
        for (const std::string& x : split(it.substr(c + 1), ',')) {
            const int cut = atoi(x.c_str());
            if (cut < at || cut + WIN >= (int) t.size()) return 1;
            const int from = at;
            const double t1 = now_ms();
            double rest = 0, joule = 0, work = 0, cycles = 0, hot = 0;
            // power, clock and temperature of the work alone, without the rests
            auto note = [&] {
                meter.end();
                joule += meter.cpu();
                work += meter.sec;
                cycles += meter.ghz * meter.sec;
                hot = std::max(hot, meter.hot);
            };
            meter.begin();
            for (; at < cut;) {
                const int k = std::min(Engine::MAX_ROWS, cut - at);
                e.forward(&t[at], k, 0, false);
                if ((at + k) / 2048 != at / 2048) {
                    note();
                    e.team.idle();
                    std::this_thread::sleep_for(std::chrono::seconds(4));
                    rest += 4000;
                    meter.begin();
                }
                at += k;
            }
            note();
            e.team.idle();
            const double ms = now_ms() - t1 - rest;
            std::vector<float> y(WIN);
            score(e, t, cut, cut + WIN, y.data());
            at += WIN;
            std::ofstream(ref + "/" + nm + ".cpu" + x, std::ios::binary).write((const char*) y.data(), WIN * 4);
            double m = 0;
            for (float v : y) m += v;
            printf("%s: tokens %d to %d at %.0f t/s; next %d: perplexity %.4f (%.0f s)\n", nm.c_str(), from, cut,
                   (cut - from) * 1e3 / ms, WIN, std::exp(m / WIN), (now_ms() - t0) / 1e3);
            if (getenv("TRIDRAKE_POWER"))
                printf("  CPU %.1f W, %.2f J per token, fast cores %.2f GHz, hottest %.0f C\n", joule / work,
                       joule / (cut - from), cycles / work, hot);
        }
        e.team.idle();
        if (const std::string s = save_conversation(saved, e, nullptr); !s.empty())
            printf("%s: not saved: %s\n", nm.c_str(), s.c_str());
    }
    return 0;
}

// long prompts: at each split the NPU has read everything before it. Reading speed, hand-over, writing speed, and the scores of the next 384 tokens three ways: read by the CPU (longref), read by the NPU, and the NPU alone
int npu_long(NpuBench b, const std::string& list) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    std::vector<double> all[2];
    for (const std::string& it : split(list, ';')) {
        const auto c = it.find(':');
        const std::string nm = it.substr(0, c);
        auto t = load<int>(ref + "/" + nm + ".ids");
        r.clear();
        double total = 0;
        for (const std::string& x : split(it.substr(c + 1), ',')) {
            const int cut = atoi(x.c_str()), had = (int) r.seen.size();
            if (cut <= had || cut + WIN >= (int) t.size()) return 1;
            e.reset();
            d.reset();
            d.choose(32768);
            if (!r.read({t.begin(), t.begin() + cut}, Drafter::WINDOW) || !r.give(e, &d)) return 1;
            total += r.read_ms;
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof ms;
            GlobalMemoryStatusEx(&ms);
            printf("%s at %d: tokens %d to %d read at %.0f t/s (%.1f s for all so far); state %.0f MB: copy out "
                   "%.0f ms, into the engine %.0f, drafter %.0f; free RAM %.1f, commit %.1f GiB\n",
                   nm.c_str(), cut, had, cut, (cut - had) * 1e3 / r.read_ms, total / 1e3, r.bytes / 1e6, r.save_ms,
                   r.fill_ms, r.draft_ms, ms.ullAvailPhys / 1073741824., ms.ullAvailPageFile / 1073741824.);
            const auto snap = e.save();
            const int next = e.next[0];
            Generated g = generate(e, &d, next, 96);
            e.load(snap);
            Generated o = generate(e, nullptr, next, 32);
            e.load(snap);
            const bool same = std::equal(o.ids.begin(), o.ids.end(), g.ids.begin());
            printf("  writing: %.1f t/s with drafts (%.2f tokens per pass), %.1f one by one, text %s\n",
                   g.ids.size() * 1e3 / g.ms, double(g.ids.size()) / g.passes, o.ids.size() * 1e3 / o.ms,
                   same ? "the same" : "DIFFERS");
            std::vector<float> npu(WIN), own(WIN), cpu = load<float>(ref + "/" + nm + ".cpu" + x);
            score(e, t, cut, cut + WIN, npu.data());
            e.team.idle();
            if (!r.own(t, cut + WIN, [&](int i, const float* p) { own[i - cut] = (float) nll_of(p, t[i + 1]); }))
                return 1;
            std::vector<double> a, b;
            double m[3] = {};
            for (int i = 0; i < WIN; ++i) {
                a.push_back(npu[i] - cpu[i]);
                b.push_back(own[i] - cpu[i]);
                m[0] += cpu[i];
                m[1] += npu[i];
                m[2] += own[i];
            }
            all[0].insert(all[0].end(), a.begin(), a.end());
            all[1].insert(all[1].end(), b.begin(), b.end());
            printf("  perplexity of the next %d: %.4f read by the CPU, %.4f by the reader, %.4f the reader alone;", WIN,
                   std::exp(m[0] / WIN), std::exp(m[1] / WIN), std::exp(m[2] / WIN));
            print_change(" after the reader", a);
            print_change(", reader alone", b);
            printf("\n");
        }
    }
    print_change("all: after the reader", all[0]);
    print_change(", the reader alone", all[1]);
    printf(", against the CPU, %d tokens\n", (int) all[0].size());

    return 0;
}

// CPU and GPU write from the same state. Then both score the tokens that really follow, the GPU in passes of 1 to 5 and behind wrong guesses: whatever
// tokens share a pass, a token's scores must be the same bit for bit.
int npu_write(NpuBench b, const std::string& list, int gen) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    Writer* const gpu = e.writer;
    if (!gpu) {
        puts("no writer: set TRIDRAKE_WRITE=gpu");
        return 1;
    }
    constexpr int SCORED = 256;
    gen = std::max(gen, 40); // the checks need so many
    int bad = 0;
    std::vector<double> change;
    for (const std::string& it : split(list, ';')) {
        const auto c = it.find(':');
        const std::string nm = it.substr(0, c);
        const auto t = load<int>(b.ref + "/" + nm + ".ids");
        const int cut = c == std::string::npos ? (int) t.size() : atoi(it.c_str() + c + 1);
        r.clear();
        e.reset();
        d.reset();
        d.choose(32768);
        if (!r.read({t.begin(), t.begin() + cut}, Drafter::WINDOW) || !r.give(e, &d)) return 1;
        const Place start(e, &d, true);
        const int next = e.next[0];
        printf("%s, %d tokens\n", nm.c_str(), cut);
        Generated g[2][2]; // [GPU][with drafts]
        for (int round = 0; round < 2; ++round)
            for (int who : {0, 1})
                for (int drafts : {1, 0}) {
                    e.writer = who ? gpu : nullptr;
                    e.wrote_from = std::min(e.wrote_from, start.n);
                    start.restore(e, &d);
                    e.team.idle();
                    Sleep(300);
                    Generated x = generate(e, drafts ? &d : nullptr, next, drafts ? gen : gen / 2);
                    e.team.idle();
                    if (who && !x.on_writer) return 1;
                    Generated& kept = g[who][drafts];
                    if (!round || x.ms < kept.ms) kept = std::move(x);
                }
        for (int who : {0, 1}) {
            const Generated &w = g[who][1], &o = g[who][0], &cpu = g[0][1];
            size_t same = 0, alone = 0;
            while (same < w.ids.size() && same < cpu.ids.size() && w.ids[same] == cpu.ids[same]) ++same;
            while (alone < o.ids.size() && o.ids[alone] == w.ids[alone]) ++alone;
            printf("  %s: %5.1f t/s with drafts, %.2f tokens per pass (%.1f ms a pass and %.1f for the guesses, %.1f "
                   "guesses); %5.1f t/s one by one, the same "
                   "text for %zu of %zu%s",
                   who ? "GPU" : "CPU", w.ids.size() * 1e3 / w.ms, double(w.ids.size()) / w.passes,
                   w.check_ms / w.passes, w.draft_ms / w.passes, double(w.guessed) / w.passes,
                   o.ids.size() * 1e3 / o.ms, alone, o.ids.size(), who ? "" : "\n");
            if (who) printf("; the CPU's text for %zu of %zu\n", same, w.ids.size());
            if (alone < o.ids.size()) {
                ++bad;
                puts("  WRONG: the guesses changed the text");
            }
        }
        // Two checks with 40 tokens and then one more. Before that one the GPU stops and begins again, once with the state that it still has and once with
        // the one that went to the engine and back: nothing may be lost. And the GPU fails in
        // the 4th pass: the engine must end where it would be if it had read the text by itself.
        const int more = 198; // any token
        auto again = [&] {
            e.wrote_from = std::min(e.wrote_from, start.n);
            start.restore(e, &d);
            e.capture = false;
        };
        const std::vector<int>& forty = g[1][1].ids;
        std::vector<float> after[2];
        for (int detour = 0; detour < 2; ++detour) {
            again();
            if (!gpu->begin(e)) return 1;
            for (int k = 0; k < 40; k += 4) {
                if (!gpu->pass(e, &forty[k], 4)) return 1;
                gpu->commit(e, 4);
            }
            if (!gpu->end(e)) return 1;
            if (detour) r.clear();
            if (!gpu->begin(e)) return 1;
            if (!gpu->pass(e, &more, 1)) return 1;
            after[detour].assign(gpu->scores(0), gpu->scores(0) + N_VOCAB);
            gpu->commit(e, 1);
            if (!gpu->end(e)) return 1;
        }
        double off = relative_error(after[1].data(), after[0].data(), N_VOCAB);
        bad += off != 0;
        printf("  the GPU's state to the engine and back: scores differ by %.6f: %s\n", off,
               off ? "WRONG" : "as expected");
        again();
        gpu->fail_after = 3;
        e.writer = gpu;
        // The engine's first thread must also be back on its own core, or everything the CPU does from then on is slow, the guesses most of all.
        GROUP_AFFINITY home{}, now{};
        GetThreadGroupAffinity(GetCurrentThread(), &home);
        const std::vector<int> ids = generate(e, &d, next, 40).ids;
        GetThreadGroupAffinity(GetCurrentThread(), &now);
        bad += now.Mask != home.Mask;
        printf("  after a failure the thread may use the cores %llx, before %llx: %s\n", (unsigned long long) now.Mask,
               (unsigned long long) home.Mask, now.Mask == home.Mask ? "as expected" : "WRONG");
        e.writer = nullptr;
        gpu->fail_after = -1;
        e.forward(&more, 1, 1, false);
        after[0].assign(e.logits.p, e.logits + N_VOCAB);
        again();
        for (size_t i = 0; i < ids.size(); i += Engine::MAX_ROWS)
            e.forward(&ids[i], (int) std::min<size_t>(Engine::MAX_ROWS, ids.size() - i), 0, false);
        e.forward(&more, 1, 1, false);
        off = relative_error(after[0].data(), e.logits.p, N_VOCAB);
        bad += off != 0;
        printf("  the GPU fails in the 4th pass: scores differ by %.6f from the engine's own: %s\n", off,
               off ? "WRONG" : "as expected");

        // The driver refuses a program while the ones before it are at work. When the CPU goes on, nothing may run any more.
        enum Refused { IN_A_DRAFT, IN_A_PASS, AT_THE_END };

        auto refused = [&](const char* where, Refused when, int after, bool lost = false) {
            again();
            e.writer = gpu;
            // with CPU and GPU in one pass the GPU has 26 layers, and so many fewer programs
            if (env_int("TRIDRAKE_HYBRID", 0)) after = after * 26 / 40;
            const int failures = gpu->failures, draft_failures = gpu->draft_failures;
            int told = 0;
            GenerateOptions o;
            o.copy =
                GenerateOptions::NEVER; // so that every pass begins with a draft: 74 to 79 programs, then 629 to 649
            o.on_token = [&](int) {
                if (++told == 40 && when == AT_THE_END) gpu->fail_program(after, lost);
                return true;
            };
            if (when != AT_THE_END) gpu->fail_program(after, lost);
            const std::vector<int> ids = generate(e, &d, next, 40, o).ids;
            const int running = gpu->unfinished();
            const bool keeps_up = d.have >= e.pos; // the draft model misses no token before the last pass
            gpu->fail_program(-1);
            e.writer = nullptr;
            double off = 0;
            if (when == IN_A_DRAFT && !lost) { // the GPU goes on writing, and guesses do not change its text
                off = !std::equal(ids.begin(), ids.end(), g[1][1].ids.begin());
            } else {
                e.forward(&more, 1, 1, false);
                std::vector<float> mine(e.logits.p, e.logits + N_VOCAB);
                again();
                for (size_t i = 0; i < ids.size(); i += Engine::MAX_ROWS)
                    e.forward(&ids[i], (int) std::min<size_t>(Engine::MAX_ROWS, ids.size() - i), 0, false);
                e.forward(&more, 1, 1, false);
                off = relative_error(mine.data(), e.logits.p, N_VOCAB);
            }
            e.team.idle();
            // if nobody knows whether the GPU has stopped after a draft, the pass that follows fails too
            const bool failed = gpu->draft_failures == draft_failures + (when == IN_A_DRAFT) &&
                                gpu->failures == failures + (when != IN_A_DRAFT || lost);
            bool good = failed && !off && (lost ? !r.ready() : !running);
            if (auto* const g = dynamic_cast<GraphReader*>(&r); g && lost) { // then nobody may write there
                const ggml_tensor* const state = g->all_parts().back()->state.delta[0];
                const auto* const x = (const float*) state->data;
                const bool cleared = std::all_of(x, x + ggml_nelements(state), [](float v) { return !v; });
                if (cleared) printf("  the state in the GPU's memory was cleared although it may be at work there\n");
                good &= !cleared && keeps_up;
            }
            bad += !good;
            printf("  a program fails %s: %s, %d programs may still run, off by %.6f: %s\n", where,
                   failed ? "noticed" : "NOT NOTICED", running, off, good ? "as expected" : "WRONG");
        };
        refused("in the first draft", IN_A_DRAFT, 40);
        refused("in the first pass", IN_A_PASS, 400);
        refused("in the 4th pass", IN_A_PASS, 2500);
        refused("when the state is to come back", AT_THE_END, 10);
        e.team.idle();
        r.clear();
        // The last check, because after this neither NPU nor GPU is used any more. So each start has one of the two.
        auto lose_the_gpu = [&] {
            if (r.name == std::string("GPU"))
                refused("in the first pass, and the GPU does not say whether it has stopped", IN_A_PASS, 400, true);
            else
                refused("in the first draft, and the GPU does not say whether it has stopped", IN_A_DRAFT, 40, true);
        };
        const int scored = std::min(SCORED, (int) t.size() - cut - 1);
        if (scored < 32) {
            if (list.ends_with(it)) lose_the_gpu();
            continue;
        }
        std::vector<float> cpu(scored), mine(scored);
        e.writer = nullptr;
        again();
        score(e, t, cut, cut + scored, cpu.data());
        e.team.idle();
        std::vector<uint64_t> alone(scored); // of every token's scores in passes of 1
        const int most = gpu->most();
        for (int way = 1; way <= most + 1;
             ++way) { // the last one: passes of `most`, of which only some tokens are right
            int differ = 0, first = -1;
            again();
            if (!gpu->begin(e)) return 1;
            for (int i = 0, round = 0; i < scored; ++round) {
                const int right = std::min(way <= most ? way : 1 + round * 5 % most, scored - i),
                          rows = way <= most ? right : most;
                std::vector<int> in(rows);
                for (int k = 0; k < rows; ++k)
                    in[k] = k < right ? t[cut + i + k] : (t[cut + i + k - right] * 31 + 977 * k) % 200000;
                // In pipeline mode force both reuse and discard. Width one stays the unpipelined reference.
                if (pipeline_requested() && way > 1 && i + rows < scored) {
                    const int n = std::min(rows, scored - i - rows);
                    std::vector<int> forecast(t.begin() + cut + i + rows, t.begin() + cut + i + rows + n);
                    if (round % 3 == 2) forecast[0] = (forecast[0] + 1) % N_VOCAB;
                    gpu->predict(forecast.data(), n);
                }
                if (!gpu->pass(e, in.data(), rows)) return 1;
                for (int k = 0; k < right; ++k, ++i) {
                    uint64_t sum = 0;
                    for (int j = 0; j < N_VOCAB; ++j) {
                        uint32_t bits;
                        memcpy(&bits, gpu->scores(k) + j, 4);
                        sum = sum * 1099511628211u + bits;
                    }
                    if (way == 1) {
                        alone[i] = sum;
                        mine[i] = (float) nll_of(gpu->scores(k), t[cut + i + 1]);
                    } else if (sum != alone[i] && !differ++) {
                        first = i;
                    }
                }
                gpu->commit(e, right);
            }
            if (!gpu->end(e)) return 1;
            if (way == 1) continue;
            bad += differ != 0;
            printf("  the next %d tokens %s", scored,
                   way <= most ? ("in passes of " + std::to_string(way)).c_str() : "with wrong guesses behind them");
            if (differ)
                printf(": the scores of %d differ from passes of 1, first at token %d: WRONG\n", differ, first);
            else
                puts(": the same scores to the bit as in passes of 1: as expected");
        }
        e.writer = gpu;
        double m[2] = {};
        std::vector<double> here;
        for (int i = 0; i < scored; ++i) {
            m[0] += cpu[i] / scored;
            m[1] += mine[i] / scored;
            here.push_back(double(mine[i]) - cpu[i]);
        }
        change.insert(change.end(), here.begin(), here.end());
        if (list.ends_with(it)) lose_the_gpu();
        printf("  their perplexity: CPU %.4f, GPU %.4f,", std::exp(m[0]), std::exp(m[1]));
        print_change("", here);
        puts("; too few tokens to judge by, see the job \"given\"");
    }
    if (!change.empty()) {
        print_change("all:", change);
        printf(", GPU against CPU, %d tokens\n", (int) change.size());
    }
    return bad;
}

// a long conversation: after `cut` tokens, each next message is read by both engines from the same point, against what the chooser expects
int npu_follow(NpuBench b, const std::string& v) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const std::string& ref = b.ref;
    const auto c = v.find(':'), sl = v.find('/');
    auto t = load<int>(ref + "/" + v.substr(0, c) + ".ids");
    const int cut = atoi(v.c_str() + c + 1);
    std::vector<int> all(t.begin(), t.begin() + cut);
    int at = cut;
    r.clear();
    e.reset();
    d.reset();
    d.choose(32768);
    if (!r.read(all, Drafter::WINDOW) || !r.give(e, &d)) return 1;
    for (const std::string& x : split(v.substr(sl + 1), ',')) {
        const int m = atoi(x.c_str());
        Generated g = generate(e, &d, e.next[0], 48);
        all.insert(all.end(), g.ids.begin(), g.ids.end());
        all.insert(all.end(), t.begin() + at, t.begin() + at + m);
        at += m;
        const int held = e.n, n = (int) all.size();
        if (n > e.ctx) return 1;
        const auto snap = e.save();
        const int unseen = n - (r.takes() ? held : (int) r.seen.size());
        PromptReader P{e, &d, &r};
        const double guess_npu = P.reader_cost(all), guess_cpu = P.cpu_cost(n - held);
        double t0 = now_ms();
        for (int i = held; i < n;) {
            const int k = std::min(Engine::MAX_ROWS, n - i);
            i += k;
            e.forward(&all[i - k], k, i == n ? 1 : 0, false);
        }
        const double cpu = now_ms() - t0;
        const int first = e.next[0];
        e.team.idle();
        e.load(snap);
        t0 = now_ms();
        r.take_ms = 0;
        if (r.takes() && !r.take(e)) return 1;
        if (!r.read(all, Drafter::WINDOW) || !r.give(e, &d)) return 1;
        const double npu = now_ms() - t0;
        printf(
            "  message of %4d tokens after %d: CPU %d tokens in %.0f ms (expected %.0f), reader %d tokens in %.0f ms "
            "(expected %.0f; take over %.0f, read %.0f, copy out %.0f, into the engine %.0f, drafter %.0f); "
            "quicker: %s, chosen: "
            "%s; next token %s\n",
            m, held, n - held, cpu, guess_cpu, unseen, npu, guess_npu, r.take_ms, r.read_ms, r.save_ms, r.fill_ms,
            r.draft_ms, cpu < npu ? "CPU" : "reader", guess_cpu <= guess_npu ? "CPU" : "reader",
            first == e.next[0] ? "the same" : "differs");
    }
    return 0;
}

// a very large 8-bit cache in NPU memory next to the mapped weights: does it fit, does the NPU reach all of it, and do prompt reads still work afterwards?
int npu_room(NpuBench b, const std::string& v) {
    Reader& r = b.r;
    const std::string& ref = b.ref;
    const double gib = atof(v.c_str());
    const auto sep = v.find(':');
    const int bufs = sep == std::string::npos ? 2 : atoi(v.c_str() + sep + 1), per = bufs > 0 ? 20 / bufs : 0;
    const int64_t nblk = int64_t(gib * 1073741824. / (20 * 2176));
    // the signed NPU code has a table of 64 mappings and aborts when it is full, which can leave the NPU unusable until a restart; the model takes about 47
    if (bufs < 1 || bufs > 8 || per * bufs != 20 || gib / bufs > 3) {
        puts("  the cache must be in 1, 2, 4 or 5 buffers of at most 3 GiB");
        return 0;
    }
    auto free_now = [](const char* w) {
        MEMORYSTATUSEX m{};
        m.dwLength = sizeof m;
        GlobalMemoryStatusEx(&m);
        printf("  %s: free RAM %.1f, commit %.1f GiB\n", w, m.ullAvailPhys / 1073741824.,
               m.ullAvailPageFile / 1073741824.);
        return std::min(m.ullAvailPhys, m.ullAvailPageFile) / 1073741824.;
    };
    printf("  %.1f GiB of 8-bit keys and values = %.0fK tokens, in %d buffers\n", gib, nblk * 4 / 1024., bufs);
    if (free_now("before") < gib + 2.9) {
        puts("  not enough room to try this safely");
        return 0;
    }
    Session::Use hold(
        r.session); // keeps the heartbeat away: the NPU library has one unlocked queue per device, and two threads in it crash the NPU
    ggml_backend_t be = ggml_backend_dev_init(npu_device().dev, nullptr);
    if (!be) return 1;
    auto ctx = [] {
        ggml_init_params p = {ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true};
        return ggml_init(p);
    };
    std::vector<ggml_context*> cs;
    std::vector<ggml_backend_buffer_t> bs;
    std::vector<ggml_tensor*> kv;
    double t = now_ms();
    bool ok = true;
    ggml_tensor* big = nullptr;
    for (int i = 0; ok && i < 20; ++i) {
        if (i % per == 0) {
            cs.push_back(ctx());
            big = ggml_new_tensor_2d(cs.back(), GGML_TYPE_I32, 544, nblk * per);
            auto b = ggml_backend_alloc_ctx_tensors(cs.back(), be);
            if (!b) {
                printf("  no memory for buffer %d of %d\n", i / per + 1, bufs);
                ok = false;
                break;
            }
            bs.push_back(b);
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        auto* x = ggml_view_2d(cs.back(), big, 544, nblk, big->nb[1], size_t(i % per) * nblk * big->nb[1]);
        if (ggml_backend_view_init(x)) {
            ok = false;
            break;
        }
        kv.push_back(
            x); /* mapped like the weights: outside the 3.5 GB of ordinary address space, read-only for the NPU */
        std::vector<std::thread> th;
        for (int w = 0; w < 6; ++w)
            th.emplace_back([=] {
                int* p = (int*) x->data;
                for (int64_t k = nblk * 544 * w / 6; k < nblk * 544 * (w + 1) / 6; ++k)
                    p[k] = int(k / 544) * 7 + int(k % 544) + i;
            });
        for (auto& h : th) h.join();
    }
    if (ok) {
        printf("  allocated and filled in %.1f s\n", (now_ms() - t) / 1e3);
        ok = free_now("with the cache") > 0;
        std::mt19937 g(3);
        std::vector<int> id(4096);
        for (auto& x : id) x = int(g() % nblk);
        std::sort(id.begin(), id.end());
        cs.push_back(ctx());
        auto* c = cs.back();
        auto* I = ggml_new_tensor_1d(c, GGML_TYPE_I32, id.size());
        auto* gr = ggml_new_graph(c);
        std::vector<ggml_tensor*> out;
        for (auto* x : kv) {
            out.push_back(ggml_get_rows(c, x, I));
            ggml_build_forward_expand(gr, out.back());
        }
        auto b = ggml_backend_alloc_ctx_tensors(c, be);
        if (!b) {
            puts("  no memory for the gathered blocks");
            ok = false;
        } else {
            bs.push_back(b);
            ggml_backend_tensor_set(I, id.data(), 0, id.size() * 4);
            // before every gather the CPU rewrites a third of the blocks in place, as it would when adding new tokens
            std::vector<int> add(id.size());
            size_t bad = 0;
            double sum = 0, most = 0;
            const int rounds = 20;
            std::vector<int> y(size_t(544) * id.size());
            for (int k = 0; k < rounds; ++k) {
                if (k)
                    for (size_t j = k % 3; j < id.size(); j += 3)
                        if (!j || id[j] != id[j - 1]) {
                            add[j] = k * 1000003;
                            for (size_t i = 0; i < kv.size(); ++i) {
                                int* p = (int*) kv[i]->data + size_t(id[j]) * 544;
                                for (int w = 0; w < 544; ++w) p[w] = id[j] * 7 + w + (int) i + add[j];
                            }
                        }
                for (size_t j = 1; j < id.size(); ++j)
                    if (id[j] == id[j - 1]) add[j] = add[j - 1];
                t = now_ms();
                const auto st = ggml_backend_graph_compute(be, gr);
                ggml_backend_synchronize(be);
                const double ms = now_ms() - t;
                if (st) {
                    puts("  the gather failed");
                    return 1;
                }
                if (k) {
                    sum += ms;
                    most = std::max(most, ms);
                } else
                    printf("  first gather, with mapping: %.0f ms\n", ms);
                for (size_t i = 0; i < out.size(); ++i) {
                    ggml_backend_tensor_get(out[i], y.data(), 0, y.size() * 4);
                    for (size_t j = 0; j < y.size(); ++j)
                        bad += y[j] != id[j / 544] * 7 + int(j % 544) + (int) i + add[j / 544];
                }
            }
            printf("  %d more gathers of 4,096 blocks from each of 20 parts (%.0f MB): %.1f ms on average, %.1f at "
                   "most, %.0f GB/s; %zu wrong values, with a third of the blocks rewritten by the CPU each time\n",
                   rounds - 1, 20 * y.size() * 4 / 1e6, sum / (rounds - 1), most,
                   20 * y.size() * 4 / 1e6 / (sum / (rounds - 1)), bad);
        }
    }
    auto t2 = load<int>(ref + "/longtext1537.ids");
    r.clear();
    if (!r.read(t2, 0)) return 1;
    printf("  a 1,537-token prompt with the cache in place: %.0f ms\n", r.read_ms);
    r.clear();
    if (!r.read(t2, 0)) return 1;
    printf("  again: %.0f ms\n", r.read_ms);
    r.clear();
    for (auto b : bs) ggml_backend_buffer_free(b);
    for (auto* c : cs) ggml_free(c);
    ggml_backend_free(be);
    free_now("after freeing it");
    return 0;
}

} // namespace tridrake::lab
