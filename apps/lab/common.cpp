#include "common.h"
#include "base/leave.h"
#include "base/options.h"
#include <sstream>
#include <thread>

namespace tridrake::lab {

std::vector<std::string> split(const std::string& list, char by) {
    std::vector<std::string> v;
    std::stringstream ss(list);
    std::string x;
    while (std::getline(ss, x, by)) v.push_back(x);
    return v;
}

std::string file_name(const std::string& path) {
    return path.substr(path.find_last_of("/\\") + 1);
}

Policy::Policy(const std::string& text) {
    const auto v = split(text, '/');
    most = atoi(v.at(0).c_str());
    if (v.size() > 1) sure = (float) atof(v[1].c_str());
    if (v.size() > 2) list = atoi(v[2].c_str());
}

std::vector<TextAt> texts_at(const std::string& ref, const std::string& list) {
    std::vector<TextAt> all;
    for (const std::string& it : split(list, ';')) {
        const auto c = it.find(':');
        const std::string name = it.substr(0, c);
        const auto ids = load<int>(ref + "/" + name + ".ids");
        int before = 0;
        for (const std::string& x : c == std::string::npos ? std::vector<std::string>{std::to_string(ids.size())}
                                                           : split(it.substr(c + 1), ',')) {
            const int cut = atoi(x.c_str());
            if (cut <= before || cut > (int) ids.size()) {
                printf("%s: wrong split %s\n", name.c_str(), x.c_str());
                leave(4);
            }
            all.push_back({name, ids, cut, before == 0});
            before = cut;
        }
    }
    return all;
}

void read_cpu(Engine& e, Drafter* d, const std::vector<int>& t) {
    for (int i = 0, n = (int) t.size(); i < n;) {
        const int k = std::min(Engine::MAX_ROWS, n - i);
        i += k;
        e.capture = d && n - i < Drafter::WINDOW;
        e.forward(&t[i - k], k, i == n ? 1 : 0, false);
        if (e.capture) d->inject();
    }
}

Generated measured(Engine& e, Drafter* d, int next, int count, DraftPolicy policy, Meter& m,
                   std::vector<std::pair<float, bool>>* calib) {
    clear_times(e);
    m.begin();
    Generated g = generate(e, d, next, count,
                           {.policy = policy,
                            .copy = env_int("TRIDRAKE_COPY", 1) ? GenerateOptions::WITH_DRAFTS : GenerateOptions::NEVER,
                            .calibration = calib});
    m.end();
    return g;
}

std::string preview(const Model& M, const std::vector<int>& ids, int most) {
    std::string s;
    for (int i = 0; i < std::min((int) ids.size(), most); ++i) s += M.text(ids[i]);
    for (char& c : s)
        if (c == '\n') c = '|';
    return s;
}

double nll_of(const float* p, int tok) {
    const double mx = *std::max_element(p, p + N_VOCAB);
    double z = 0;
    for (int j = 0; j < N_VOCAB; ++j) z += std::exp(p[j] - mx);
    return -(p[tok] - mx - std::log(z));
}

void score(Engine& e, const std::vector<int>& t, int from, int to, float* out) {
    for (int i = from; i < to; i += Engine::MAX_ROWS) {
        const int k = std::min(Engine::MAX_ROWS, to - i);
        e.forward(&t[i], k, k, false);
        std::vector<std::thread> th;
        for (int w = 0; w < 6; ++w)
            th.emplace_back([&, w] {
                for (int r = w; r < k; r += 6)
                    out[i - from + r] = (float) nll_of(e.logits + size_t(r) * N_VOCAB, t[i + r + 1]);
            });
        for (auto& h : th) h.join();
    }
}

void print_change(const char* what, const std::vector<double>& v) {
    double m = 0, s = 0;
    for (double x : v) m += x;
    m /= v.size();
    for (double x : v) s += (x - m) * (x - m);
    printf("%s %+.2f%% (error bar %.2f%%)", what, 100 * (std::exp(m) - 1),
           100 * std::sqrt(s / (v.size() - 1) / v.size()));
}

template <class T> static double error(const T* a, const T* b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) {
        d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        s += double(b[i]) * b[i];
    }
    return std::sqrt(d / (s + 1e-30));
}

double relative_error(const float* a, const float* b, size_t n) {
    return error(a, b, n);
}

double relative_error(const f16* a, const f16* b, size_t n) {
    return error(a, b, n);
}

void clear_times(Engine& e) {
    e.team.idle();
    memset(e.team.tm, 0, sizeof e.team.tm);
    memset(e.io_sum, 0, sizeof e.io_sum);
    e.rescans = 0;
    for (auto& m : e.team.me) m.busy = 0;
}

void print_stages(Engine& e, int passes, double ms) {
    const double k = tick_ms();
    double busy = 0;
    for (int t = 0; t < e.team.T; ++t) busy += e.team.me[t].busy * k;
    printf("      threads busy %.0f%% of the time; ms per pass:", 100 * busy / (ms * e.team.T));
    for (int i = 0; i < T_COUNT; ++i)
        if (e.team.tm[i]) printf(" %s %.2f,", TAG_NAME[i], e.team.tm[i] * k / passes);
    printf("\n      block rescans %llu; n-gram reads: wake %.2f, pages %.2f, convert %.2f ms\n", e.rescans,
           e.io_sum[0] * k / passes, e.io_sum[1] * k / passes, e.io_sum[2] * k / passes);
}

void print_timing(const Reader& r, int n) {
    const double all = r.read_ms + r.save_ms + r.fill_ms + r.draft_ms;
    printf("%s read %d tokens in %.0f ms (%.0f t/s); state %.0f MB: copy out %.0f ms, into the engine %.0f ms, "
           "drafter %.0f ms; in all %.0f ms, %.0f t/s\n",
           r.name, n, r.read_ms, n * 1e3 / r.read_ms, r.bytes / 1e6, r.save_ms, r.fill_ms, r.draft_ms, all,
           n * 1e3 / all);
}

} // namespace tridrake::lab
