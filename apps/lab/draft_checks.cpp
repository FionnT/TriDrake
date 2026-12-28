// The drafter: its guesses against llama.cpp's own, and real generation with drafts
#include "base/options.h"
#include "common.h"
#include "run/saved.h"
#include <map>

namespace tridrake::lab {

// the drafter against llama.cpp's own DFlash2, from the same known tokens
int drafts(DraftBench b) {
    Engine& e = b.e;
    Drafter& d = b.d;
    const std::string& ref = b.ref;
    const char* names[] = {"newcode", "prose", "reason", "edit", "longtext1537"};
    const int K = 7;
    int sa = 0, all = 0;
    for (const char* nm : names) {
        auto t = load<int>(ref + "/" + nm + ".ids"), g = load<int>(ref + "/" + nm + ".greedy"),
             want = load<int>(ref + "/" + nm + ".drafts");
        auto wp = load<float>(ref + "/" + nm + ".dprob"), lat = load<float>(ref + "/" + nm + ".lattice");
        const int steps = (int) want.size() / K;
        e.reset();
        d.reset();
        for (int i = 0, n = (int) t.size(); i < n;) {
            const int r = std::min(Engine::MAX_ROWS, n - i);
            i += r;
            e.forward(&t[i - r], r, i == n ? 1 : 0, false);
            d.inject();
        }
        int same = 0, first = 0, n = 0;
        double sum[K + 1] = {}, ref_sum[K + 1] = {}, pd = 0;
        for (int i = 0; i < steps; ++i) {
            d.keep = i == 0;
            d.draft(g[i], K);
            if (!i) {
                double a = 0;
                int hit = 0, tot = 0;
                for (int j = 1; j <= K; ++j) {
                    const float* row = &lat[size_t(j) * N_EMBD];
                    for (int k = 0; k < 16; ++k) {
                        ++tot;
                        const float id = d.lattice[((j - 1) * 16 + k) * 2];
                        for (int q = 0; q < 16; ++q)
                            if (row[q] == id) {
                                ++hit;
                                int prev = 0;
                                for (int z = 0; z < 16; ++z)
                                    if (j > 1 && lat[size_t(j - 1) * N_EMBD + z] == (float) d.guess[j - 2]) prev = z;
                                a = std::max(a, (double) std::fabs(row[(1 + prev) * 16 + q] -
                                                                   d.lattice[((j - 1) * 16 + k) * 2 + 1]));
                            }
                    }
                }
                printf("  %s, first draft: %d of %d candidates in common, largest score difference %.3f\n", nm, hit,
                       tot, a);
            }
            bool ok = true, rok = true;
            int right = 0, rright = 0;
            for (int j = 0; j < K; ++j) {
                same += d.guess[j] == want[i * K + j];
                if (!j) {
                    first += d.guess[0] == want[i * K];
                    pd = std::max(pd, (double) std::fabs(d.prob[0] - wp[i * K]));
                }
                if (i + j + 1 < (int) g.size()) {
                    ok = ok && d.guess[j] == g[i + j + 1];
                    rok = rok && want[i * K + j] == g[i + j + 1];
                    right += ok;
                    rright += rok;
                }
            }
            if (i + K < (int) g.size()) {
                ++n;
                for (int k = 1; k <= K; ++k) {
                    sum[k] += 1 + std::min(right, k);
                    ref_sum[k] += 1 + std::min(rright, k);
                }
            }
            e.forward(&g[i], 1, 1, false);
        }
        sa += same;
        all += steps * K;
        printf("%-13s same guess %d of %d, first guess %d of %d | tokens per pass with k guesses, engine / llama.cpp:",
               nm, same, steps * K, first, steps);
        for (int k = 1; k <= K; ++k) printf("  %.2f/%.2f", sum[k] / n, ref_sum[k] / n);
        printf("\n");
    }
    printf("same guesses in all: %d of %d (%.1f%%)\n", sa, all, 100.0 * sa / all);
    return 0;
}

int draft(DraftBench b, const std::string& files, int gen, const std::string& policies) {
    Engine& e = b.e;
    Drafter& d = b.d;
    std::map<std::string, std::vector<double>> rate;
    std::vector<std::pair<float, bool>> cal;
    int bad = 0;
    for (const std::string& f : split(files, ';')) {
        auto t = load<int>(f);
        const std::string nm = file_name(f);
        Meter m;
        e.reset();
        d.reset();
        double t0 = now_ms();
        read_cpu(e, &d, t);
        const double pre = now_ms() - t0;
        const int first = e.next[0];
        const auto snap = e.save();
        const Generated base = measured(e, nullptr, first, gen, {}, m);
        printf("prompt %d tokens at %.0f t/s with draft features\n", (int) t.size(), t.size() * 1e3 / pre);
        printf("%-18s one by one    %6.2f t/s, %.2f ms per token\n", nm.c_str(), gen * 1e3 / base.ms, base.ms / gen);
        if (getenv("TRIDRAKE_POWER")) m.print(gen, "token");
        rate["one by one"].push_back(gen * 1e3 / base.ms);
        for (const std::string& p : split(policies, ';')) {
            const Policy policy(p);
            e.load(snap);
            d.rewind(snap.n, 0);
            d.choose(policy.list);
            Sleep(1200);
            const Generated r = measured(e, &d, first, gen, policy, m, policy.sure == 0 ? &cal : nullptr);
            const int n = (int) r.ids.size();
            int same = 0;
            while (same < gen && r.ids[same] == base.ids[same]) ++same;
            bad += same < gen;
            printf("  up to %d, sure %.2f, list %6d  %6.2f t/s (%+.0f%%) | %.2f tokens per pass, %d of %d guesses kept "
                   "| draft %.2f ms, check %.2f ms per pass | %s\n",
                   policy.most, policy.sure, policy.list, n * 1e3 / r.ms,
                   100 * ((n * 1e3 / r.ms) / (gen * 1e3 / base.ms) - 1), double(n) / r.passes, r.kept, r.guessed,
                   r.draft_ms / r.passes, r.check_ms / r.passes,
                   same >= gen ? "text identical" : ("DIFFERS at " + std::to_string(same)).c_str());
            rate[p].push_back(n * 1e3 / r.ms);
            if (getenv("TRIDRAKE_POWER")) {
                m.print(n, "token");
                print_stages(e, r.passes, r.ms);
            }
        }
    }
    printf("mean over texts (total time):");
    for (auto& [k, v] : rate) {
        double s = 0;
        for (double x : v) s += 1 / x;
        printf("  [%s] %.2f t/s", k.c_str(), v.size() / s);
    }
    printf("\n");
    if (!cal.empty()) {
        printf("how often a guess was right, by the drafter's own running probability:");
        for (int b = 0; b < 10; ++b) {
            int n = 0, k = 0;
            for (auto& [p, ok] : cal)
                if (p >= b * .1f && (p < (b + 1) * .1f || b == 9)) {
                    ++n;
                    k += ok;
                }
            if (n) printf("  %.1f: %d%% of %d", b * .1, 100 * k / n, n);
        }
        printf("\n");
    }
    return bad ? 1 : 0;
}

void DraftDuel::write(const std::string& name) {
    constexpr int END = 248046;
    const auto snap = e.save();
    const int next = e.next[0];
    Generated g[2];
    for (Drafter* one : d) one->choose(32768);
    for (int k = 0; k < 2; ++k) {
        const int w = (k + states) & 1;
        int left = COUNT;
        GenerateOptions o;
        o.on_token = [&](int id) {
            return --left > 0 && id != END;
        };
        g[w] = generate(e, d[w], next, COUNT, o);
        e.load(snap);
        d[w]->rewind(snap.n, 0);
    }
    ++states;
    const Generated one = generate(e, nullptr, next, PLAIN);
    e.load(snap);
    plain += (int) one.ids.size();
    plain_ms += one.ms;
    printf("%-13s %6d |", name.c_str(), snap.n);
    for (int w = 0; w < 2; ++w) {
        const int n = (int) g[w].ids.size();
        printf(" %s: %.2f tokens per pass, %3d of %3d kept, %5.1f t/s |", w ? "other" : "ours", double(n) / g[w].passes,
               g[w].kept, g[w].guessed, n * 1e3 / g[w].ms);
        tokens[w] += n;
        passes[w] += g[w].passes;
        guessed[w] += g[w].guessed;
        kept[w] += g[w].kept;
        ms[w] += g[w].ms;
    }
    const bool same = g[0].ids == g[1].ids;
    different += !same;
    printf(" one by one %.1f t/s | %d tokens, text %s\n", one.ids.size() * 1e3 / one.ms, (int) g[0].ids.size(),
           same ? "the same" : "DIFFERS");
}

void DraftDuel::record(const std::string& name, FILE* to, int count) {
    constexpr int END = 248046, K = Drafter::MAX_BATCH - 1;
    const auto snap = e.save();
    int id = e.next[0], n = 0;
    for (Drafter* one : d) one->choose(32768);
    e.capture = true;
    double ms = 0;
    for (; n < count && id != END; ++n) {
        fprintf(to, "%s %d %d", name.c_str(), snap.n, id);
        for (Drafter* one : d) {
            one->draft(id, K);
            for (int k = 0; k < K; ++k) fprintf(to, " %d %.4f", one->guess[k], one->prob[k]);
        }
        fputc('\n', to);
        const double t = now_ms();
        e.forward(&id, 1, 1, false);
        ms += now_ms() - t;
        id = e.next[0];
    }
    e.team.idle();
    e.load(snap);
    for (Drafter* one : d) one->rewind(snap.n, 0);
    fflush(to);
    printf("%-13s %6d | %d positions recorded, %.1f ms per token\n", name.c_str(), snap.n, n, ms / std::max(1, n));
    Sleep(4000); // the laptop gets hot otherwise
}

int DraftDuel::result() const {
    for (int w = 0; w < 2; ++w)
        printf("all, %-5s: %.3f tokens per pass, %d of %d kept (%.0f%%), %.1f t/s\n", w ? "other" : "ours",
               double(tokens[w]) / passes[w], kept[w], guessed[w], 100. * kept[w] / std::max(1, guessed[w]),
               tokens[w] * 1e3 / ms[w]);
    printf("all, one by one: %.1f t/s\n", plain * 1e3 / plain_ms);
    if (!guessed[0] || !guessed[1]) puts("one of the models made no guess at all: this comparison is worth nothing");
    return different || !guessed[0] || !guessed[1];
}

// DraftDuel from states read by the CPU, which rests 4 s after about every 2,048 tokens
int versus(DraftBench b, const std::string& model, const std::string& list, const std::string& record) {
    Engine& e = b.e;
    Drafter other(model, e, 0);
    DraftDuel duel(e, b.d, other);
    FILE* f = record.empty() ? nullptr : fopen(record.c_str(), "w");
    if (!f && !record.empty()) return 1;
    int since = 0;
    for (const TextAt& x : texts_at(b.ref, list)) {
        if (x.cut + DraftDuel::RECORD > e.ctx) return 1;
        if (x.first) {
            e.reset();
            for (Drafter* one : duel.d) one->reset();
        }
        e.capture = true;
        while (e.n < x.cut) {
            const int k = std::min(Engine::MAX_ROWS, x.cut - e.n);
            e.forward(&x.ids[e.n], k, e.n + k == x.cut ? 1 : 0, false);
            for (Drafter* one : duel.d) one->inject();
            if ((since += k) >= 2048) {
                e.team.idle();
                Sleep(4000);
                since = 0;
            }
        }
        if (f)
            duel.record(x.name, f, DraftDuel::RECORD);
        else
            duel.write(x.name);
    }
    if (!f) return duel.result();
    return fclose(f);
}

// Going on after saving, another conversation and loading, against going on without all that: logits and text must be the same bits.
// The state is saved right after a drafted answer, when the engine still has updates to apply. The last round saves without the drafter's
// part and loads into an engine with a drafter: other guesses, same text. TRIDRAKE_FILL=n: also time n made-up tokens.
int saved(DraftBench b, const std::string& file, const std::string& folder) {
    Engine& e = b.e;
    Drafter& d = b.d;
    const auto t = load<int>(file);
    const std::string path = folder + "/lab.tridrake";
    const std::vector<int> message(t.begin(), t.begin() + std::min<size_t>(t.size(), 5));
    std::vector<float> logits[4];
    std::vector<int> ids[4];
    int passes[4], bad = 0;
    auto timed = [&](const char* what, auto&& f) {
        const double t0 = now_ms();
        const std::string error = f();
        const double ms = now_ms() - t0;
        WIN32_FILE_ATTRIBUTE_DATA a{};
        GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &a);
        const double gb = ((uint64_t(a.nFileSizeHigh) << 32) | a.nFileSizeLow) / 1e9;
        printf("  %s %d tokens: %.2f GB in %.2f s, %.1f GB/s%s%s\n", what, e.n, gb, ms / 1e3, gb * 1e3 / ms,
               error.empty() ? "" : "; ", error.c_str());
        bad += !error.empty();
    };
    for (int detour = 0; detour < 4; ++detour) { // 1: with the drafter, 2: without, 3: with another one
        e.reset();
        d.reset();
        d.choose(32768);
        read_cpu(e, &d, t);
        generate(e, &d, e.next[0], 40);
        if (detour) {
            timed("saved", [&] { return save_conversation(path, e, detour == 2 ? nullptr : &d); });
            if (detour == 3) { // as if another draft model had written it: its fingerprint is at byte 24
                std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
                f.seekp(24).write("another!", 8);
            }
            e.reset();
            d.reset();
            read_cpu(e, &d, {t.begin() + 100, t.begin() + 400});
            generate(e, &d, e.next[0], 20);
            timed("loaded", [&] { return load_conversation(path, e, &d); });
            if (detour > 1) bad += d.have != 0;
        }
        if (e.capture && d.have < e.n) d.inject(); // as PromptReader does
        e.capture = true;
        e.forward(message.data(), (int) message.size(), 1, false);
        d.inject();
        logits[detour].assign(e.logits.p, e.logits + N_VOCAB);
        const Generated g = generate(e, &d, e.next[0], 48);
        ids[detour] = g.ids;
        passes[detour] = g.passes;
    }
    for (int k = 1; k < 4; ++k) {
        const bool same = !memcmp(logits[0].data(), logits[k].data(), N_VOCAB * 4), text = ids[0] == ids[k];
        bad += !same || !text;
        printf("  going on after loading%s: logits %s, text %s, %d passes, without the detour %d\n",
               k == 3   ? " what another draft model has left"
               : k == 2 ? " what was saved without the drafter"
                        : "",
               same ? "identical" : "DIFFER", text ? "identical" : "DIFFERS", passes[k], passes[0]);
    }
    if (const int fill = env_int("TRIDRAKE_FILL", 0)) {
        e.reset();
        e.pretend(fill);
        timed("saved", [&] { return save_conversation(path, e, nullptr); });
        timed("loaded", [&] { return load_conversation(path, e, nullptr); });
    }
    DeleteFileA(path.c_str());
    return bad;
}

} // namespace tridrake::lab
