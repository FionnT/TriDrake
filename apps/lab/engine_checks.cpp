// The CPU engine on its own: accuracy against llama.cpp, exactness across pass widths, speed
#include "common.h"
#include "model/formats.h"
#include <map>
#include <mutex>
#include <thread>

namespace tridrake::lab {

namespace {

struct Rec {
    int64_t ne[4];
    const float* d;
};

} // namespace

int check(Bench b) {
    Engine& e = b.e;
    const std::string& ref = b.ref;
    auto blob = load<uint8_t>(ref + "/taps.bin");
    std::map<std::string, std::vector<Rec>> R;
    int bad = 0;
    for (size_t o = 0; o < blob.size();) {
        std::string nm = (const char*) &blob[o];
        int32_t h[5];
        memcpy(h, &blob[o + 64], 20);
        Rec r;
        int64_t n = 1;
        for (int i = 0; i < 4; ++i) n *= r.ne[i] = h[i];
        r.d = (const float*) &blob[o + 84];
        o += 84 + n * 4;
        if (!h[4]) R[nm].push_back(r);
    }
    auto ids = load<int>(ref + "/newcode.ids");
    std::map<std::string, size_t> seen;
    std::map<std::string, std::string> line;
    int shown = 0;

    struct Sum {
        double worst = 0;
        int layer = -1;
    };

    std::map<std::string, Sum> sum;
    std::map<std::string, std::vector<double>> local;
    std::mutex one; // the n-gram rows come from a thread of their own
    e.tap = [&](const char* name, int l, const float* x, int per) {
        std::lock_guard<std::mutex> hold(one);
        std::string k = l >= 0 && strcmp(name, "after_ple") ? std::string(name) + "-" + std::to_string(l) : name;
        int row0 = 0, rows = e.R;
        if (per < 0) {
            row0 = -per - 1;
            rows = 1;
            per = N_EMBD;
        }
        auto it = R.find(k);
        if (it == R.end()) it = R.find(std::string(name));
        if (it == R.end()) return;
        const size_t i = seen[k];
        if (per < 0 || rows == 1 || true) {
            if (row0 + rows == e.R) seen[k]++;
        }
        if (i >= it->second.size()) return;
        const Rec& r = it->second[i];
        const int64_t have = r.ne[0] * r.ne[1] * r.ne[2] * r.ne[3];
        if (have != int64_t(per) * e.R) {
            if (shown++ < 20)
                printf("  %s: size differs, reference [%lld %lld %lld %lld], engine %d x %d\n", k.c_str(), r.ne[0],
                       r.ne[1], r.ne[2], r.ne[3], per, e.R);
            return;
        }
        if (e.reseed && !strcmp(name, "l_last")) {
            double a = 0, b = 0;
            for (int64_t j = 0; j < have; ++j) {
                double d = x[j] - r.d[j];
                a += d * d;
                b += double(r.d[j]) * r.d[j];
            }
            local[name].push_back(std::sqrt(a / b));
            memcpy(e.streams.p, r.d, have * 4);
            return;
        }
        double a = 0, b = 0;
        for (int64_t j = 0; j < int64_t(per) * rows; ++j) {
            const double y = r.d[int64_t(row0) * per + j], d = x[j] - y;
            a += d * d;
            b += y * y;
        }
        const double err = std::sqrt(a / (b + 1e-30));
        if (e.reseed) {
            local[name].push_back(err);
            return;
        }
        auto& s = sum[name];
        if (getenv("TRIDRAKE_TRACE") && l < 12) printf("  %-22s rows %d error %.6f\n", k.c_str(), rows, err);
        if (!(err <= s.worst)) {
            s.worst = err;
            s.layer = l;
        }
        if (err > 0.08 || err != err) {
            ++bad;
            if (shown++ < 24) printf("  %s, pass of %d rows: relative error %.4f\n", k.c_str(), e.R, err);
        }
    };
    e.reseed = true;
    e.reset();
    e.forward(ids.data(), 9, 9, false);
    for (auto& [k, v] : local) {
        printf("  alone %-16s", k.c_str());
        for (double x : v) printf(" %.4f", x);
        printf("\n");
    }
    e.reseed = false;
    seen.clear();
    e.reset();
    e.forward(ids.data(), 9, 9, false);
    e.forward(&ids[9], 1, 1, false);
    e.tap = nullptr;
    for (auto& [k, s] : sum) printf("  %-18s largest relative error %.5f at layer %d\n", k.c_str(), s.worst, s.layer);
    printf("inner tensors above 8%% error: %d\n", bad);
    if (getenv("TRIDRAKE_TRACE")) return 0;

    const char* names[] = {"newcode", "prose", "reason", "edit", "longtext1537"};
    int same = 0, all = 0;
    for (const char* nm : names) {
        auto t = load<int>(ref + "/" + nm + ".ids"), g = load<int>(ref + "/" + nm + ".greedy");
        auto mar = load<float>(ref + "/" + nm + ".margin"), lg = load<float>(ref + "/" + nm + ".logits");
        e.reset();
        double t0 = now_ms();
        read_cpu(e, nullptr, t);
        const double pre = now_ms() - t0;
        double a = 0, b = 0, m1 = 0, m2 = 0;
        for (int i = 0; i < N_VOCAB; ++i) {
            m1 += e.logits[i];
            m2 += lg[i];
        }
        m1 /= N_VOCAB;
        m2 /= N_VOCAB;
        for (int i = 0; i < N_VOCAB; ++i) {
            double d = (e.logits[i] - m1) - (lg[i] - m2);
            a += d * d;
            b += (lg[i] - m2) * (lg[i] - m2);
        }
        int ok = 0, first = -1;
        float fm = 0, worst = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            if (e.next[0] == g[i])
                ++ok;
            else {
                if (first < 0) {
                    first = (int) i;
                    fm = mar[i];
                }
                worst = std::max(worst, mar[i]);
            }
            e.forward(&g[i], 1, 1, false);
        }
        same += ok;
        all += (int) g.size();
        printf("%-13s %4d tokens, prefill %3.0f t/s, last logits differ %.3f; same next token %d of %d", nm,
               (int) t.size(), t.size() * 1e3 / pre, std::sqrt(a / b), ok, (int) g.size());
        if (first >= 0)
            printf(" (first miss at %d, llama.cpp's lead there %.2f; largest lead at a miss %.2f)", first, fm, worst);
        printf("\n");
    }
    auto t = load<int>(ref + "/longtext1537.ids");
    auto rn = load<float>(ref + "/nll.bin");
    e.reset();
    double s = 0, sr = 0;
    const int N = 256;
    for (int i = 0; i < N; i += 32) {
        e.forward(&t[i], 32, 32, false);
        for (int r = 0; r < 32 && i + r < N - 1; ++r) {
            const float* p = e.logits + size_t(r) * N_VOCAB;
            double mx = *std::max_element(p, p + N_VOCAB), z = 0;
            for (int k = 0; k < N_VOCAB; ++k) z += std::exp(p[k] - mx);
            s -= p[t[i + r + 1]] - mx - std::log(z);
            sr += rn[i + r];
        }
    }
    const double p = std::exp(s / (N - 1)), q = std::exp(sr / (N - 1));
    printf("perplexity %.4f, stock llama.cpp %.4f (%+.2f%%); same next token %d of %d\n", p, q, 100 * (p / q - 1), same,
           all);
    return 0;
}

// probability of every next token, compared token by token with stock llama.cpp; error bars are one standard error of the paired difference
int nll(Bench b, const std::string& names) {
    Engine& e = b.e;
    const std::string& ref = b.ref;
    std::vector<double> d, c;
    auto line = [](const char* what, const std::vector<double>& v) {
        double m = 0, s = 0;
        for (double x : v) m += x;
        m /= v.size();
        for (double x : v) s += (x - m) * (x - m);
        const double se = std::sqrt(s / (v.size() - 1) / v.size());
        printf("  %-44s perplexity %+.2f%% (error bar %.2f%%), spread per token %.3f, n %d\n", what,
               100 * (std::exp(m) - 1), 100 * se, std::sqrt(s / v.size()), (int) v.size());
    };
    for (const std::string& nm : split(names, ';')) {
        auto t = load<int>(ref + "/" + nm + ".ids");
        auto a = load<float>(ref + "/" + nm + ".nll256"), b = load<float>(ref + "/" + nm + ".nll32");
        const int N = (int) t.size();
        std::vector<double> x(N - 1), y(N - 1);
        e.reset();
        double s = 0, r0 = 0;
        const bool guess = getenv("TRIDRAKE_GUESS");
        for (int i = 0, k = 0, round = 0; i < N; i += k, ++round) {
            if (guess) {
                k = std::min(1 + round * 7 % 4, N - i);
                int in[4];
                for (int r = 0; r < 4; ++r) in[r] = r < k ? t[i + r] : (t[i + r - k] * 31 + 977 * r) % 200000;
                e.forward(in, 4, 4, true);
                e.commit(k);
            } else {
                k = std::min(32, N - i);
                e.forward(&t[i], k, k, false);
            }
            std::vector<std::thread> th;
            for (int w = 0; w < 6; ++w)
                th.emplace_back([&, w] {
                    for (int r = w; r < k; r += 6) {
                        if (i + r + 1 >= N) continue;
                        const float* p = e.logits + size_t(r) * N_VOCAB;
                        double mx = *std::max_element(p, p + N_VOCAB), z = 0;
                        for (int j = 0; j < N_VOCAB; ++j) z += std::exp(p[j] - mx);
                        x[i + r] = -(p[t[i + r + 1]] - mx - std::log(z));
                    }
                });
            for (auto& h : th) h.join();
        }
        for (int i = 0; i < N - 1; ++i) {
            s += x[i];
            r0 += a[i];
            y[i] = b[i] - a[i];
            x[i] -= a[i];
        }
        printf("%s: engine %.4f, stock llama.cpp %.4f\n", nm.c_str(), std::exp(s / (N - 1)), std::exp(r0 / (N - 1)));
        line("engine vs llama.cpp", x);
        line("llama.cpp batches of 32 vs 256", y);
        d.insert(d.end(), x.begin(), x.end());
        c.insert(c.end(), y.begin(), y.end());
    }
    puts("all texts");
    line("engine vs llama.cpp", d);
    line("llama.cpp batches of 32 vs 256", c);
    return 0;
}

// every pass width must give bit-identical logits: the same tokens one by one, in committed groups of w, and with wrong guesses behind them
int widths(Bench b) {
    Engine& e = b.e;
    const std::string& ref = b.ref;
    auto t = load<int>(ref + "/newcode.ids"), g = load<int>(ref + "/newcode.greedy");
    const int N = 48;
    std::vector<float> want(size_t(N) * N_VOCAB);
    int bad = 0;
    e.reset();
    read_cpu(e, nullptr, t);
    for (int i = 0; i < N; ++i) {
        e.forward(&g[i], 1, 1, false);
        memcpy(&want[size_t(i) * N_VOCAB], e.logits.p, N_VOCAB * 4);
    }
    for (int w : {2, 3, 4, 6, 8})
        for (int wrong : {0, 1}) {
            e.reset();
            read_cpu(e, nullptr, t);
            int diff = 0;
            const int good = wrong ? w - 1 : w;
            for (int i = 0; i + good <= N; i += good) {
                int in[8];
                for (int r = 0; r < w; ++r) in[r] = r < good ? g[i + r] : 1234 + i;
                e.forward(in, w, w, true);
                e.commit(good);
                for (int r = 0; r < good; ++r)
                    diff += memcmp(e.logits + size_t(r) * N_VOCAB, &want[size_t(i + r) * N_VOCAB], N_VOCAB * 4) != 0;
            }
            bad += diff;
            printf("  passes of %d rows%s: %d of %d rows differ from one-token passes\n", w,
                   wrong ? ", last guess wrong" : "", diff, N / good * good);
        }
    return bad ? 1 : 0;
}

int speed(Bench b, const std::string& files, int gen, int rows) {
    Engine& e = b.e;
    const Model& M = b.M;
    for (const std::string& f : split(files, ';')) {
        auto t = load<int>(f);
        const int fill = env_int("TRIDRAKE_FILL", 0);
        e.reset();
        if (fill) e.pretend(fill);
        double t0 = now_ms();
        read_cpu(e, nullptr, t);
        const double pre = now_ms() - t0;
        std::vector<int> out;
        std::vector<double> ms;
        Meter m;
        clear_times(e);
        m.begin();
        t0 = now_ms();
        for (int i = 0; i < gen; ++i) {
            int k = e.next[0];
            out.push_back(k);
            double a = now_ms();
            e.forward(&k, 1, 1, false);
            ms.push_back(now_ms() - a);
            if (gen >= 512 && i % 128 == 127) {
                static double w0;
                if (i == 127) w0 = t0;
                const double w = now_ms();
                printf("      tokens %4d-%4d: %.2f t/s\n", i - 126, i + 1, 128e3 / (w - w0));
                w0 = w;
            }
        }
        const double tot = now_ms() - t0;
        m.end();
        e.team.idle();
        std::sort(ms.begin(), ms.end());
        printf("%s: prompt %d at %.0f t/s; %d tokens greedy: %.2f t/s, median %.2f ms, slowest tenth %.2f ms\n",
               f.substr(f.find_last_of("/\\") + 1).c_str(), (int) t.size(), t.size() * 1e3 / pre, gen, gen * 1e3 / tot,
               ms[ms.size() / 2], ms[ms.size() * 9 / 10]);
        m.print(gen, "token");
        print_stages(e, gen, tot);
        printf("      ids");
        for (int i = 0; i < std::min(gen, 12); ++i) printf(" %d", out[i]);
        std::string s;
        for (int i = 0; i < std::min(gen, 40); ++i) s += M.text(out[i]);
        for (char& c : s)
            if (c == '\n') c = '|';
        printf("\n      text: %s\n", s.c_str());
        if (rows > 1) { // replay the same tokens as if every guess were right; choices must match the one-token run
            e.reset();
            if (fill) e.pretend(fill);
            read_cpu(e, nullptr, t);
            int bad = 0, passes = 0;
            ms.clear();
            clear_times(e);
            m.begin();
            t0 = now_ms();
            for (int i = 0; i + rows < gen; i += rows, ++passes) {
                double a = now_ms();
                e.forward(&out[i], rows, rows, true);
                int k = 0;
                while (k + 1 < rows && e.next[k] == out[i + k + 1]) ++k;
                if (k + 1 < rows) ++bad;
                e.commit(rows);
                ms.push_back(now_ms() - a);
            }
            const double w = now_ms() - t0;
            m.end();
            e.team.idle();
            std::sort(ms.begin(), ms.end());
            printf("      %d-token passes: median %.2f ms, mean %.2f ms, slowest tenth %.2f ms; %d of %d passes chose "
                   "differently from the one-token run\n",
                   rows, ms[ms.size() / 2], w / passes, ms[ms.size() * 9 / 10], bad, passes);
            m.print(passes * rows, "token");
            print_stages(e, passes, w);
        }
    }
    return 0;
}

// the experts' tile layout: same results as the layout in the file, and how fast
// tile kernels against the ordinary ones on real experts, one thread: numbers, then speed with weights in L2 and in RAM
int formats(const Model& M, double load_ms) {
    struct Line {
        int count = 0;
        double before = 0, after = 0;
    };

    std::map<std::string, Line> lines;
    double made = 0;
    for (const auto& [name, at] : M.where) {
        const ggml_tensor *file = ggml_get_tensor(M.files[at.first].shapes, name.c_str()), *now = M.tensor(name).first;
        std::string part = name;
        if (!part.compare(0, 4, "blk.")) {
            if (atoi(name.c_str() + 4) >= N_LAYER) continue;
            part = part.substr(part.find('.', 4) + 1);
        }
        const bool experts = part.find("_exps.") != std::string::npos;
        const ggml_type to = experts ? tile_type(now->type) : now->type;
        const double bytes = experts ? double(ggml_nelements(now)) / 1024 * tile_bytes(to) : double(ggml_nbytes(now));
        char text[160];
        snprintf(text, sizeof text, "%-26s %-8s -> %s%s%s", part.c_str(), ggml_type_name(file->type),
                 ggml_type_name(to), experts ? " tiles" : "",
                 experts && !tiles_are_exact(now->type) ? ", rounded" : "");
        Line& l = lines[text];
        ++l.count;
        l.before += ggml_nbytes(file) / 1e9;
        l.after += bytes / 1e9;
        if (!experts && now->type != file->type) made += bytes / 1e9;
    }
    for (const auto& [text, l] : lines)
        printf("%-66s %3d x  %7.3f GB, %7.3f GB\n", text.c_str(), l.count, l.before, l.after);
    printf("%zu files; loaded in %.2f s; %zu weights converted, %.2f GB; NPU and GPU need %.2f GB for the weights\n",
           M.files.size(), load_ms / 1e3, M.made.size(), made, M.shared_gb());
    return 0;
}

int tiles(Model& M) {
    int bad = 0;

    struct Case {
        const char* n;
        Mat m;
        int rows, in;
    };

    const Case cs[] = {{"gate Q4_K", {}, N_FF, N_EMBD},
                       {"gate Q5_K", {}, N_FF, N_EMBD},
                       {"down Q6_K", {}, N_EMBD, N_FF},
                       {"down Q5_K", {}, N_EMBD, N_FF}};
    SetThreadAffinityMask(GetCurrentThread(), 1 << 8);
    for (Case c : cs) {
        const bool up = c.in == N_EMBD;
        const ggml_type want = strstr(c.n, "Q4") ? GGML_TYPE_Q4_K : strstr(c.n, "Q5") ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K;
        for (auto& y : M.L) {
            const Mat& m = up ? y.gate : y.down;
            if (m.type == want) {
                c.m = m;
                break;
            }
        }
        if (!c.m.p) {
            printf("%s: none\n", c.n);
            continue;
        }
        const int nex = 24, strips = c.rows / 32, nb = c.in / 256;
        Buffer<uint8_t> t;
        Tiles T = make_tiles(nullptr, want, c.in);
        t.alloc(T.strip * strips * nex);
        T.p = t.p;
        for (int x = 0; x < nex; ++x)
            for (int s = 0; s < strips; ++s)
                for (int k = 0; k < T.kt; ++k)
                    pack_tile(want, c.m.p + (size_t(x) * c.rows + s * 32) * c.m.rb, c.m.rb, k,
                              t + (size_t(x) * strips + s) * T.strip + k * T.bytes);
        std::vector<float> xs(8 * c.in);
        uint32_t z = 7;
        for (float& f : xs) {
            z = z * 1664525 + 1013904223;
            f = float(int32_t(z)) * 1e-9f;
        }
        std::vector<uint8_t> q(8 * nb * 292);
        const uint8_t* x[8];
        for (int i = 0; i < 8; ++i) {
            x[i] = &q[i * nb * 292];
            for (int b = 0; b < nb; ++b) q8k(&xs[i * c.in + b * 256], (uint8_t*) x[i] + b * 292);
        }
        double worst = 0;
        int width = 0;
        for (int s = 0; s < strips * nex; ++s) {
            float a[8 * 32], b[8 * 32], o[32];
            mul(c.m, c.m.p + size_t(s) * 32 * c.m.rb, 32, x, 8, a, 32);
            mul(T, s, x, 8, b);
            double e2 = 0, n2 = 0;
            for (int i = 0; i < 256; ++i) {
                e2 += (a[i] - b[i]) * (a[i] - b[i]);
                n2 += a[i] * a[i];
            }
            worst = std::max(worst, std::sqrt(e2 / n2));
            for (int i = 0; i < 8; ++i) {
                mul(T, s, x + i, 1, o);
                width += memcmp(o, b + i * 32, 128) != 0;
            }
        }
        printf("%-10s worst error against the file's layout %.1e; one-column results that differ from eight-column "
               "ones: %d |",
               c.n, worst, width);
        bad += worst > 2e-3 || width;
        for (int nc : {1, 4}) {
            double ms[2][2] = {};
            for (int where = 0; where < 2; ++where)
                for (int kind = 0; kind < 2; ++kind) {
                    const int span = where ? strips * nex : strips / 4, reps = where ? 3 : 3 * nex * 4;
                    float o[8 * 32];
                    const double t0 = now_ms();
                    for (int r = 0; r < reps; ++r)
                        for (int s = 0; s < span; ++s)
                            if (kind)
                                mul(T, s, x, nc, o);
                            else
                                mul(c.m, c.m.p + size_t(s) * 32 * c.m.rb, 32, x, nc, o, 32);
                    ms[where][kind] = (now_ms() - t0) / (double(reps) * span) * 1e3;
                }
            printf(" %d col: file %.2f/%.2f us, tiles %.2f/%.2f us per strip (L2/RAM)", nc, ms[0][0], ms[1][0],
                   ms[0][1], ms[1][1]);
        }
        printf("\n");
        VirtualFree(t.p, 0, MEM_RELEASE);
    }
    return bad ? 1 : 0;
}

} // namespace tridrake::lab
