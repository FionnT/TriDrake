// What must stay right when something changes hands or fails: conversations that wait while the cache moves, beginnings that two texts share, and a draft
// model that fails on the GPU in the middle of an answer.
#include "npu_jobs.h"
#include "accel/room.h"

namespace tridrake::lab {

namespace {

// keys and values of the first n tokens, as they lie in the cache
std::vector<uint8_t> rows_of(const Engine& e, int n) {
    std::vector<uint8_t> all;
    for (int a = 0; a < N_SPARSE; ++a)
        for (const uint8_t* from : {e.cache.key(a, 0, 0), e.cache.value(a, 0, 0)})
            all.insert(all.end(), from, from + size_t(n) * KvCache::ROW_BYTES);
    return all;
}

int different_rows(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int n) {
    int bad = 0;
    for (int p = 0; p < n; ++p) {
        bool same = true;
        for (int k = 0; k < 2 * N_SPARSE && same; ++k) {
            const size_t at = (size_t(k) * n + p) * KvCache::ROW_BYTES;
            same = !memcmp(&a[at], &b[at], KvCache::ROW_BYTES);
        }
        bad += !same;
    }
    return bad;
}

const char* verdict(bool good) {
    return good ? "as expected" : "WRONG";
}

} // namespace

// A long text on the CPU, then a short one, whose answer the GPU writes: so the engine moves from its own cache into the GPU's. Then back to the long one. All of its
// rows must still be there. The second time the engine has left the GPU's cache before, because there was no room for more.
// It has to be the first job, with TRIDRAKE_WRITE=gpu; for the second time `both` with TRIDRAKE_ROWS=4096 and a longer TRIDRAKE_CTX.
int npu_waiting(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    constexpr int LONG = 3000;
    if (!e.writer || t.size() < LONG + 100 || r.shares_cache(e)) {
        puts("this has to be the first job, with TRIDRAKE_WRITE=gpu and a text of 3,100 tokens");
        return 1;
    }
    int bad = 0;
    for (int round = 0; round < 2; ++round) {
        if (round) {
            if (!e.more_rows) break; // only with the NPU the cache begins small and grows
            graphics_room_taken = 1000;
            e.reach(e.cache.rows() + 1);
            graphics_room_taken = 0;
        }
        e.reset();
        d.reset();
        PromptReader P{e, &d, nullptr}; // the CPU reads
        P.marks = 2;
        P.shelf.most = size_t(2) << 30;
        std::vector<int> first(t.begin(), t.begin() + LONG);
        const std::vector<int> second(t.begin() + LONG, t.begin() + LONG + 60);
        P.read(first);
        const auto before = rows_of(e, LONG);
        P.read(second);
        const bool own = !r.shares_cache(e);
        GenerateOptions o;
        o.on_token = [&](int) {
            P.before_next();
            return true;
        };
        const Generated g = generate(e, &d, e.next[0], 24, o);
        first.insert(first.end(), t.begin() + LONG, t.begin() + LONG + 5);
        P.read(first);
        const int lost = P.kept == LONG ? different_rows(before, rows_of(e, LONG), LONG) : -1;
        const bool good = own && g.on_writer && r.shares_cache(e) && !lost;
        bad += !good;
        printf("  a text of %d tokens waits while the engine moves into the GPU's cache%s: %d tokens kept, %d of their "
               "rows "
               "changed: %s\n",
               LONG, round ? " again" : "", P.kept, lost, verdict(good));
    }
    return bad;
}

// Two texts that begin with the same 1,100 tokens, and then these alone. The place behind them is remembered without scores, so it must not be the end of a read:
// the next word would be chosen by the scores of another text.
int npu_beginning(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    constexpr int SAME = 1100, MORE = 40;
    if (t.size() < 3 * SAME) return 1;
    auto text = [&](int behind) {
        std::vector<int> x(t.begin(), t.begin() + SAME);
        if (behind) x.insert(x.end(), t.begin() + behind, t.begin() + behind + MORE);
        return x;
    };
    int bad = 0;
    for (const bool reader : {false, true})
        for (const bool aside : {false, true}) {
            std::vector<float> scores[2];
            int kept = 0;
            for (const bool fresh : {true, false}) {
                r.clear();
                e.reset();
                d.reset();
                PromptReader P{e, &d, reader ? &r : nullptr};
                P.marks = 2;
                P.shelf.most = size_t(2) << 30;
                if (!fresh) {
                    P.read(text(1500));
                    P.read(text(2000));
                    if (aside) P.read({t.begin() + SAME, t.begin() + 2 * SAME});
                }
                P.read(text(0));
                kept = P.kept;
                scores[fresh].assign(e.logits.p, e.logits + N_VOCAB);
            }
            const double off = relative_error(scores[0].data(), scores[1].data(), N_VOCAB);
            const bool good = reader ? off < 0.35 : off == 0; // read in two goes, the reader rounds differently
            bad += !good;
            printf("  the beginning that two texts share, alone, read by the %s%s: %d tokens kept, scores differ by "
                   "%.4f from reading it "
                   "afresh: %s\n",
                   reader ? r.name : "CPU", aside ? ", after another text" : "", kept, off, verdict(good));
        }
    return bad;
}

// Answers of 8 to 40 tokens. Before the end there is no room for guesses, and the draft model must keep up all the same: it has the features of the last pass
// only, and once it is behind, the next answer begins with a gap.
static bool every_length(NpuBench b, const TextAt& x) {
    Engine& e = b.e;
    Drafter& d = b.d;
    b.r.clear();
    e.reset();
    d.reset();
    d.choose(32768);
    if (!b.r.read({x.ids.begin(), x.ids.begin() + x.cut}, Drafter::WINDOW) || !b.r.give(e, &d)) return false;
    const Place start(e, &d, true);
    const int next = e.next[0], failures = e.writer->draft_failures;
    std::vector<int> longest;
    int behind = 0, other = 0;
    for (int n = 40; n >= 8; --n) {
        e.wrote_from = std::min(e.wrote_from, start.n);
        start.restore(e, &d);
        const Generated g = generate(e, &d, next, n);
        if (longest.empty()) longest = g.ids;
        behind += d.have != e.n;
        other += (int) g.ids.size() != n || !std::equal(g.ids.begin(), g.ids.end(), longest.begin());
    }
    const int failed = e.writer->draft_failures - failures;
    const bool good = !behind && !other && !failed;
    printf("  %s, %d tokens, answers of 8 to 40 tokens: draft model behind after %d of them, failed %d times, other "
           "text %d times: %s\n",
           x.name.c_str(), x.cut, behind, failed, other, verdict(good));
    return good;
}

// The GPU's draft model fails after so many drafts. The CPU goes on with it: the same text, and guesses that are still good.
int npu_draft_fails(NpuBench b, const std::string& list, int gen) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    if (!e.writer) {
        puts("no writer: set TRIDRAKE_WRITE=gpu");
        return 1;
    }
    int bad = 0;
    for (const TextAt& x : texts_at(b.ref, list)) {
        bad += !every_length(b, x);
        Generated whole;
        for (const int after : {-1, 0, 1, 4, 9}) {
            r.clear();
            e.reset();
            d.reset();
            d.choose(32768);
            if (!r.read({x.ids.begin(), x.ids.begin() + x.cut}, Drafter::WINDOW) || !r.give(e, &d)) return 1;
            e.writer->fail_draft_after = after;
            Generated g = generate(e, &d, e.next[0], gen);
            e.writer->fail_draft_after = -1;
            if (after < 0) {
                whole = std::move(g);
                printf(
                    "  %s, %d tokens: %.2f tokens per pass, %d of %d guesses right, %d passes copied from the text\n",
                    x.name.c_str(), x.cut, double(whole.ids.size()) / whole.passes, whole.kept, whole.guessed,
                    whole.copied);
                continue;
            }
            const double same = double(g.kept) / std::max(whole.kept, 1);
            const bool good = g.on_writer && g.ids == whole.ids && d.have == e.n && same > 0.8;
            bad += !good;
            printf("    the GPU's draft model fails after %d drafts: text %s, %.0f%% of the right guesses, features of "
                   "%d of %d tokens: %s\n",
                   after, g.ids == whole.ids ? "the same" : "DIFFERENT", 100 * same, d.have, e.n, verdict(good));
        }
    }
    return bad;
}

// The SSD fails: for a moment, which nobody may notice; while a text is read; and in the middle of the answer. The last two end with an error. When the
// file can be read again, the same question gets the same answer as without all that.
int npu_rows_missing(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    constexpr int LONG = 3000, WRITE = 40;
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    if (t.size() < LONG) return 1;
    const std::vector<int> text(t.begin(), t.begin() + LONG);
    auto fail = [&](int tries) {
        for (auto& f : e.M.files) f.pieces->to_fail = tries;
    };
    auto forget = [&] {
        b.r.clear();
        e.reset();
        d.reset();
        d.choose(32768);
    };
    int bad = 0;
    for (const bool reader : {false, true}) {
        std::vector<int> want;
        for (const char* when : {"never", "for a moment", "while the text is read", "in the answer"}) {
            const bool never = !strcmp(when, "never"), moment = !strcmp(when, "for a moment"),
                       reading = !strcmp(when, "while the text is read");
            forget();
            PromptReader P{e, &d, reader ? &b.r : nullptr};
            P.marks = 2;
            if (moment) fail(3);
            if (reading)
                P.progress =
                    [&](int n) { // the reader fetches the rows of its second batch before it is done with the first
                        if (n > 0 || reader) fail(INT_MAX);
                    };
            const bool read = P.read(text);
            P.progress = nullptr;
            bool good = read != reading && (read || P.problem == Model::NO_ROWS);
            if (!read) {
                fail(0);
                good &= P.read(text);
            }
            GenerateOptions o;
            int written = 0;
            if (!never && !moment && !reading)
                o.on_token = [&](int) {
                    if (++written == 10) fail(INT_MAX);
                    return true;
                };
            Generated g = generate(e, &d, e.next[0], WRITE, o);
            if (o.on_token) {
                fail(0);
                good &= g.failed && g.ids.size() >= 10 && g.ids.size() < want.size() &&
                        e.history.size() == LONG + g.ids.size() && std::equal(g.ids.begin(), g.ids.end(), want.begin());
                good &= P.read(text);
                g = generate(e, &d, e.next[0], WRITE);
            }
            if (never) want = g.ids;
            good &= !g.failed && g.ids == want && P.r == (reader ? &b.r : nullptr);
            bad += !good;
            printf("  read by the %s, the SSD fails %s: %s\n", reader ? b.r.name : "CPU", when, verdict(good));
        }
    }
    return bad;
}

// Memory runs short and comes back. That is no failure: the CPU goes on from what has been read, and the same PromptReader lets the reader read again, even
// in the middle of a text. min_free makes RAM scarce, graphics_room_taken graphics memory. What was read before that ran out is not to be trusted.
int npu_memory(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    Reader& r = b.r;
    constexpr int BATCH = 512, LONG = BATCH + 600, NEXT = 400, WRITE = 32;
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    if (!r.takes() || t.size() < LONG + NEXT || e.ctx < LONG + NEXT + 2 * WRITE) return 1;
    const std::vector<int> text(t.begin(), t.begin() + LONG);
    const int usual_batch = r.batch;
    const double usual = r.min_free;
    int bad = 0;

    struct Answer {
        std::vector<float> scores;
        std::vector<int> ids;
    };

    auto answer = [&] {
        Answer a;
        a.scores.assign(e.logits.p, e.logits + N_VOCAB);
        a.ids = generate(e, &d, e.next[0], WRITE).ids;
        return a;
    };
    auto start = [&] {
        r.clear();
        e.reset();
        d.reset();
        d.choose(32768);
        r.batch = BATCH;
    };
    // The first batch by the reader, the rest by the CPU, without any shortage: as two texts, and as one whose reading is stopped there. These two may differ a
    // little, because the end of a text also needs scores, and with the experts on the CPU the NPU then rounds the last layer's keys and values
    // differently: by 1%, and both are equally far from the CPU's own. What memory runs short in must be the same as the second to the bit.
    PromptReader first{e, &d, &r}, rest{e, &d, nullptr};
    start();
    first.read({text.begin(), text.begin() + BATCH});
    rest.read(text);
    const Answer two_texts = answer();
    start();
    std::atomic<bool> stop{false};
    r.stop = &stop;
    r.progress = [&](int) {
        stop = true;
    };
    const bool stopped = !r.read(text, Drafter::WINDOW) && r.stopped && r.give_unfinished(e, &d);
    r.stop = nullptr;
    r.progress = {};
    rest.read(text);
    const Answer planned = answer();
    const double apart = relative_error(planned.scores.data(), two_texts.scores.data(), N_VOCAB);
    bad += !stopped || apart > 0.02;
    printf("  read up to there on purpose: as a text of its own and stopped, scores differ by %.4f: %s\n", apart,
           verdict(stopped && apart <= 0.02));
    for (const char* const what : {"RAM", "graphics memory", "RAM and graphics memory"}) {
        const bool ram = *what == 'R', graphics = !ram || what[3];
        auto scarce = [&](bool yes) {
            if (graphics) graphics_room_taken = yes ? 1000 : 0;
            if (ram) r.min_free = yes ? 1000 : usual;
        };
        for (const int back_at : {0, LONG, BATCH + 128}) { // 0: there is none from the start; LONG: not before the end
            if (ram && graphics && back_at != LONG) continue;
            start();
            PromptReader P{e, &d, &r};
            bool gone = !back_at;
            scarce(gone);
            P.progress = [&](int n) {
                gone |= n >= BATCH;
                if (back_at) scarce(gone && n < back_at);
            };
            P.read(text);
            P.progress = {};
            scarce(false);
            const int fast = P.fast, cpu = P.cpu;
            const Answer now = answer();
            // the next message, to the same PromptReader
            std::vector<int> more = text;
            more.insert(more.end(), now.ids.begin(), now.ids.end());
            more.insert(more.end(), t.begin() + LONG, t.begin() + LONG + NEXT);
            P.read(more);
            const bool returned = P.r && P.fast >= NEXT && !P.cpu;
            bool good = returned && fast + cpu == LONG;
            if (!back_at)
                good &= !fast;
            else if (back_at < LONG)
                good &= fast == LONG - cpu && cpu == (graphics ? back_at : back_at - BATCH);
            else if (graphics)
                good &= !fast;
            else
                good &= fast == BATCH && now.scores == planned.scores && now.ids == planned.ids;
            const double off = relative_error(now.scores.data(), planned.scores.data(), N_VOCAB);
            good &= off < 0.35; // CPU and reader round differently
            bad += !good;
            printf(
                "  %s is short %s: %d tokens read by the reader, %d by the CPU, scores differ by %.4f; next message: "
                "%d and %d: %s\n",
                what,
                !back_at         ? "from the start"
                : back_at < LONG ? "for a while"
                                 : "after the first batch",
                fast, cpu, off, P.fast, P.cpu, verdict(good));
        }
    }
    r.batch = usual_batch;
    return bad;
}

} // namespace tridrake::lab
