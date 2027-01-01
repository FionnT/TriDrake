// A cache that begins small and grows, while the NPU gives layers back (GraphReader::make_room). Start it with TRIDRAKE_WRITE=gpu TRIDRAKE_ROWS=512.
#include "npu_jobs.h"
#include "accel/graph_reader.h"
#include "accel/room.h"
#include <algorithm>

namespace tridrake::lab {

static std::vector<uint8_t> rows_of(const Engine& e, int n) {
    std::vector<uint8_t> x;
    for (int a = 0; a < N_SPARSE; ++a)
        for (const uint8_t* p : {e.cache.key(a, 0, 0), e.cache.value(a, 0, 0)})
            x.insert(x.end(), p, p + n * KvCache::ROW_BYTES);
    return x;
}

int npu_grow(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    auto* const r = dynamic_cast<GraphReader*>(&b.r);
    if (!r || !e.writer || r->rows() * 16 > e.ctx) {
        puts("this needs a cache that grows: both, TRIDRAKE_WRITE=gpu, TRIDRAKE_ROWS=512 and TRIDRAKE_CTX=32768");
        return 1;
    }
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    const int from = r->rows(), layers = r->npu_layers();
    int bad = 0;
    auto verdict = [&](bool ok) {
        bad += !ok;
        puts(ok ? ": as expected" : ": WRONG");
    };

    struct Result {
        std::vector<float> logits;
        std::vector<int> text;
        bool on_writer = false;
        double ms = 0;
    };

    // reads up to each of these places and writes; nothing before `at` is read again
    auto once = [&](const std::vector<int>& places, int write, int at = 0) {
        Result x;
        if (!at) {
            r->clear();
            e.reset();
        }
        d.reset();
        d.choose(32768);
        const double t0 = now_ms();
        for (int n : places)
            if (!r->read({t.begin(), t.begin() + n}, Drafter::WINDOW) || !r->give(e, &d)) {
                ++bad;
                return x;
            }
        x.ms = now_ms() - t0;
        x.logits.assign(e.logits.p, e.logits + N_VOCAB);
        Generated g = generate(e, &d, e.next[0], write);
        x.text = std::move(g.ids);
        x.on_writer = g.on_writer;
        return x;
    };
    auto compare = [&](const Result& a, const Result& b) {
        printf("; the same again: logits differ by %.6f, text %s",
               relative_error(a.logits.data(), b.logits.data(), N_VOCAB), a.text == b.text ? "the same" : "DIFFERS");
        return a.logits == b.logits && a.text == b.text && a.on_writer && b.on_writer;
    };
    const Result first = once({from - 100}, 40);

    // First the cache has to grow for it, then it is large enough already. Nothing else differs, so both give the same numbers, bit for bit.
    graphics_room_taken = -8; // the NPU keeps its layers
    for (int step : {0, 1}) {
        const int before = r->rows();
        const std::vector<int> places = step ? std::vector{from, 3 * from} : std::vector{from - 100};
        const int write = step ? 40 : 200;
        const Result grown = once(places, write);
        printf("  %5d to %5d rows %s", before, r->rows(), step ? "for the next message" : "in the middle of writing");
        const bool ok = r->rows() == 2 * before && r->npu_layers() == layers;
        verdict(compare(grown, once(places, write)) && ok);
    }

    // Other programs seem to take so much that the NPU has to give layers back: two, if the four that are worth it remain, then all. What has been
    // read stays, and the text can go on.
    for (bool all : {false, true}) {
        const int before = r->rows(), had = r->npu_layers(), n = before - before / 4, more = before + before / 8,
                  back = std::min(2, had - 4);
        if (!all && back < 1) continue;
        once({n}, 0);
        const std::vector<uint8_t> rows = rows_of(e, n);
        const Room room = graphics_room();
        const double cache = 20. * KvCache::ROW_BYTES * before / 1073741824.;
        // what the last layers give back, by their real size: with many layers a guess for each would be off by more than one of them
        double short_of = 0;
        for (int l = all ? 3 : had - back; l < had; ++l) short_of += b.M.shared_gb(l, l + 1) / 1.073741824;
        graphics_room_taken = room.limit - room.used - 1.3 * cache - r->reserve() + short_of - 0.25;
        const double t0 = now_ms();
        const bool grew = r->make_room(more);
        const double ms = now_ms() - t0;
        graphics_room_taken = -8;
        const int now = r->npu_layers();
        printf("  %5d to %5d rows, and the NPU gives back %d of %d layers, %.1f s: %d rows are %s", before, r->rows(),
               had - now, had, ms / 1e3, n, rows == rows_of(e, n) ? "the same" : "DIFFERENT");
        const bool ok = grew && r->rows() == 2 * before && rows == rows_of(e, n) && (all ? !now : now && now < had);
        const Result goes_on = once({more}, 40, n), again = once({more}, 40);
        const double off = relative_error(goes_on.logits.data(), again.logits.data(), N_VOCAB);
        printf("; going on from there against reading it all again: logits differ by %.3f", off);
        verdict(ok && off < 0.3 && goes_on.on_writer && r->rows() == 2 * before);
    }

    // a short cache again, and the NPU has its layers back
    const int before = r->rows();
    const double t0 = now_ms();
    r->shrink(from);
    graphics_room_taken = 0;
    printf("  %5d to %5d rows, and the NPU has %d layers again, %.1f s", before, r->rows(), r->npu_layers(),
           (now_ms() - t0) / 1e3);
    const bool ok = r->rows() == from && r->npu_layers() == layers;
    verdict(compare(first, once({from - 100}, 40)) && ok);

    // A long text read at once: the cache grows several times between two batches. First the NPU must give layers back on the way, and the GPU goes on with
    // them. Then it keeps them all, so nothing differs from reading into a cache that is long enough.
    const int most = std::min((int) t.size(), e.ctx) - 700;
    const Room room = graphics_room();
    graphics_room_taken = room.limit - room.used - r->reserve() - 0.25;
    const Result fewer = once({most}, 40);
    const int left = r->npu_layers();
    printf("  %5d to %5d rows while a text of %d tokens is read, and the NPU goes from %d to %d layers", from,
           r->rows(), most, layers, left);
    const bool fell = r->rows() >= most && left < layers && fewer.on_writer;
    graphics_room_taken = -8;
    r->shrink(from);
    const bool back = r->rows() == from && r->npu_layers() == layers;
    const Result grown = once({most}, 40);
    const bool whole = back && r->rows() >= most && r->npu_layers() == layers;
    const Result long_enough = once({most}, 40);
    const double off = relative_error(fewer.logits.data(), long_enough.logits.data(), N_VOCAB);
    printf(": logits differ by %.3f from those with all layers", off);
    verdict(fell && off < 0.3);
    printf("  %5d to %5d rows while it is read, and the NPU keeps its layers", from, r->rows());
    verdict(compare(grown, long_enough) && whole);
    graphics_room_taken = 0;
    return bad;
}

// The cache cannot grow, although there seemed to be room for it: the memory of a layer is refused, or the NPU does not take it back. The reader has failed
// then, but the engine works in that memory and must go on with everything that it had. The same start as for `grow`.
int npu_grow_fails(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    auto* const r = dynamic_cast<GraphReader*>(&b.r);
    if (!r || !e.writer || r->rows() * 16 > e.ctx || r->npu_layers() < 4) {
        puts("this needs a cache that grows: both, TRIDRAKE_WRITE=gpu, TRIDRAKE_ROWS=512 and TRIDRAKE_CTX=32768");
        return 1;
    }
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    Writer* const w = e.writer;
    int bad = 0;
    for (const int at : {0, 5, -1}) { // the sparse layer without memory; -1: the NPU
        const int rows = r->rows(), n = rows - rows / 4,
                  count = rows / 4 + 40; // the answer goes beyond the end of the cache
        std::vector<int> text[2];
        std::vector<float> logits[2];
        bool as_planned = false;
        for (int k = 0; k < 2; ++k) { // with the failure, then without
            r->clear();
            e.reset();
            if (!r->read({t.begin(), t.begin() + n}, 0) || !r->give(e, nullptr)) return 1;
            if (!k) {
                const std::vector<uint8_t> before = rows_of(e, n);
                DeviceState::resize_fails_at = at;
                Part::hold_fails = at < 0;
                as_planned = !r->make_room(2 * rows) && !r->ready() && r->shares_cache(e) && rows_of(e, n) == before;
            }
            e.writer = k ? nullptr : w; // after the failure the GPU must refuse by itself
            const Generated g = generate(e, nullptr, e.next[0], count);
            e.writer = w;
            text[k] = g.ids;
            logits[k].assign(e.logits.p, e.logits + N_VOCAB);
            if (k) continue;
            // it goes on in memory of its own, unless the GPU has made the cache longer before the NPU refused
            as_planned &= !g.on_writer && r->shares_cache(e) == (at < 0);
            DeviceState::resize_fails_at = -1;
            Part::hold_fails = false;
            r->stage = Reader::READY;                        // only here: the next attempt puts everything right
            as_planned &= r->make_room(2 * rows + (at < 0)); // then the GPU has made its cache longer already
        }
        const bool ok = as_planned && text[0] == text[1] && logits[0] == logits[1];
        bad += !ok;
        printf("  %5d rows cannot become %5d, %s: text %s, logits differ by %.6f: %s\n", rows, 2 * rows,
               at < 0 ? "because the NPU does not take them"
               : at   ? "in the middle"
                      : "from the start",
               text[0] == text[1] ? "the same" : "DIFFERENT",
               relative_error(logits[0].data(), logits[1].data(), N_VOCAB), ok ? "as expected" : "WRONG");
    }
    return bad;
}

// The same where it is likeliest: a text has been read, and there is no room for the answer. What was read must reach the engine all the same, and nothing is read
// again; the CPU writes, and reads the next message. A reader that has failed does nothing more. The same start as for `grow`.
int npu_room_fails(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    auto* const r = dynamic_cast<GraphReader*>(&b.r);
    if (!r || !e.writer || r->rows() * 16 > e.ctx || r->npu_layers() < 4) {
        puts("this needs a cache that grows: both, TRIDRAKE_WRITE=gpu, TRIDRAKE_ROWS=512 and TRIDRAKE_CTX=32768");
        return 1;
    }
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    Writer* const w = e.writer;
    int bad = 0;
    graphics_room_taken = -8;         // the NPU keeps its layers
    for (const int at : {0, 5, -1}) { // the sparse layer without memory; -1: the NPU
        const int rows = r->rows(), n = rows - rows / 8, layers = r->npu_layers();
        std::vector<int> text[2], more[2];
        std::vector<float> logits[2][3];
        bool as_planned = true;
        for (int k = 0; k < 2; ++k) { // with the failure, then without
            auto keep = [&](int which) {
                logits[k][which].assign(e.logits.p, e.logits + N_VOCAB);
            };
            r->clear();
            e.reset();
            d.reset();
            d.choose(32768);
            e.writer = k ? nullptr : w; // after the failure the GPU must refuse by itself
            if (!k) {
                DeviceState::resize_fails_at = at;
                Part::hold_fails = at < 0;
            }
            PromptReader P{e, &d, r};
            std::vector<int> all(t.begin(), t.begin() + n);
            as_planned &= P.read(all) && P.fast == n && !P.cpu;
            // the case that matters: the NPU was to have layers, but has let go of their state
            if (!k)
                as_planned &= !P.r && !r->ready() && r->npu_layers() == layers && !r->all_parts()[0]->state.delta[0];
            keep(0);
            const Generated g = generate(e, &d, e.next[0], 40);
            as_planned &= !g.on_writer;
            text[k] = g.ids;
            keep(1);
            if (!k) as_planned &= !r->read({t.begin(), t.begin() + 100}, 0) && !r->take(e);
            all.insert(all.end(), g.ids.begin(), g.ids.end());
            all.insert(all.end(), t.begin() + n, t.begin() + n + 50);
            as_planned &= P.read(all) && P.kept == n + 40 && P.cpu == 50;
            keep(2);
            more[k] = generate(e, &d, e.next[0], 8).ids;
            e.writer = w;
            if (k) continue;
            DeviceState::resize_fails_at = -1;
            Part::hold_fails = false;
            r->stage = Reader::READY; // only here: the next attempt puts everything right
            as_planned &= r->make_room(r->rows() == rows ? 2 * rows : r->rows() + 1) && r->npu_layers() == layers;
        }
        const bool same = text[0] == text[1] && more[0] == more[1] && logits[0][0] == logits[1][0] &&
                          logits[0][1] == logits[1][1] && logits[0][2] == logits[1][2];
        bad += !(as_planned && same);
        printf("  %d tokens are read into %d rows, and there is no room for the answer, %s: %s; answer and next "
               "message %s: %s\n",
               n, rows,
               at < 0 ? "because the NPU does not take it"
               : at   ? "in the middle"
                      : "from the start",
               as_planned ? "the CPU goes on, nothing is read again" : "NOT AS PLANNED",
               same ? "the same" : "DIFFERENT", as_planned && same ? "as expected" : "WRONG");
    }
    graphics_room_taken = 0;
    return bad;
}

// For a long text the NPU gets layers for itself, and before the GPU writes it gets them back (GraphReader::spread and gather). Here with a shorter text,
// as if the change took no time. TRIDRAKE_WRITE=gpu, and a longer TRIDRAKE_CTX than the text.
int npu_spread(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    Drafter& d = b.d;
    auto* const r = dynamic_cast<GraphReader*>(&b.r);
    if (!r || !e.writer || r->npu_layers() < 4) {
        puts("this needs both, with TRIDRAKE_WRITE=gpu");
        return 1;
    }
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    const std::vector<int> text(t.begin(), t.begin() + std::min<int>((int) t.size(), std::min(12000, e.ctx - 4096)));
    Writer* const w = e.writer;
    const int layers = r->npu_layers();
    int bad = 0;
    auto verdict = [&](bool ok) {
        bad += !ok;
        puts(ok ? ": as expected" : ": WRONG");
    };

    struct Result {
        std::vector<float> read, written; // scores
        std::vector<int> text;
        bool on_writer = false;
        int layers = 0; // while it was read
        double ms = 0;
    };

    auto once = [&](bool spread, bool gpu_writes) {
        Result x;
        r->clear();
        e.reset();
        d.reset();
        d.choose(32768);
        change_costs = spread ? 0 : 1;
        const double t0 = now_ms();
        const bool good = r->read(text, Drafter::WINDOW) && r->give(e, &d);
        change_costs = 1;
        x.ms = now_ms() - t0;
        x.layers = r->npu_layers();
        if (!good) return x;
        x.read.assign(e.logits.p, e.logits + N_VOCAB);
        e.writer = gpu_writes ? w : nullptr;
        Generated g = generate(e, &d, e.next[0], 60);
        e.writer = w;
        x.text = std::move(g.ids);
        x.on_writer = g.on_writer;
        x.written.assign(e.logits.p, e.logits + N_VOCAB);
        return x;
    };
    auto same = [&](const Result& a, const Result& b) {
        return a.read == b.read && a.written == b.written && a.text == b.text;
    };
    const Result usual = once(false, true), usual_cpu = once(false, false);
    printf("  as usual, %d layers on the NPU: %d tokens in %.1f s", usual.layers, (int) text.size(), usual.ms / 1e3);
    verdict(usual.on_writer && usual.layers == layers);
    const Result there = once(true, true);
    printf("  %d layers, back to %d before the GPU writes: %.1f s with the change, logits differ by %.3f", there.layers,
           r->npu_layers(), there.ms / 1e3, relative_error(there.read.data(), usual.read.data(), N_VOCAB));
    verdict(there.on_writer && there.layers > layers && r->npu_layers() <= layers &&
            relative_error(there.read.data(), usual.read.data(), N_VOCAB) < 0.3);
    graphics_room_taken = -8; // the NPU gets the layers that it had at first
    r->shrink(r->rows() / 2);
    const Result again = once(false, true);
    graphics_room_taken = 0;
    printf("  as usual again, %d layers: the same numbers as before the change: %s", again.layers,
           same(again, usual) ? "yes" : "NO");
    verdict(again.layers == layers && same(again, usual) && again.on_writer);
    const Result cpu = once(true, false); // the CPU writes with experts that lie in the NPU's memory
    const int apart = r->npu_layers();
    const bool gathered = r->gather();
    const Result cpu_later = once(true, false);
    printf("  the CPU writes while the NPU has %d layers: twice the same: %s", apart,
           same(cpu, cpu_later) ? "yes" : "NO");
    verdict(gathered && same(cpu, cpu_later) && cpu.text.size() == usual_cpu.text.size() && !cpu.on_writer);
    r->gather();
    // The GPU does not get its layers back after a text has been read, here a short one. The engine still gets what was read, and writes with experts in the NPU's
    // memory.
    {
        const std::vector<int> brief(text.begin(), text.begin() + std::min<int>((int) text.size(), 6000));
        std::vector<int> written[2];
        std::vector<float> scores[2];
        bool as_planned = true;
        int had[2];
        for (int k = 0; k < 2; ++k) { // with the failure, then without; the CPU writes both times
            r->clear();
            e.reset();
            d.reset();
            d.choose(32768);
            e.writer =
                k ? nullptr
                  : w; // after the failure the GPU must refuse by itself. Without a writer nobody asks for the layers
            PromptReader P{e, &d, r};
            P.progress = [&](int n) {
                Part::fetch_fails = !k && n == (int) brief.size();
            };
            change_costs = 0;
            as_planned &= P.read(brief) && P.fast == (int) brief.size() && !P.cpu;
            change_costs = 1;
            Part::fetch_fails = false;
            had[k] = r->npu_layers();
            as_planned &= had[k] > layers && r->ready() == (k == 1) && !P.r == (k == 0);
            scores[k].assign(e.logits.p, e.logits + N_VOCAB);
            const Generated g = generate(e, &d, e.next[0], 60);
            as_planned &= !g.on_writer;
            written[k] = g.ids;
            e.writer = w;
            r->stage = Reader::READY; // only here: the next attempt puts everything right
            as_planned &= r->gather();
        }
        printf("  the GPU does not get its layers back, the NPU keeps %d: the CPU goes on with what was read, text %s",
               had[0], written[0] == written[1] ? "the same" : "DIFFERENT");
        verdict(as_planned && had[0] == had[1] && scores[0] == scores[1] && written[0] == written[1]);
    }
    // The NPU refuses in the middle of the change: the reader has failed, but the engine must have all its experts.
    Part::hold_fails = true;
    r->clear();
    e.reset();
    d.reset();
    change_costs = 0;
    const bool refused = !r->read(text, 0) && !r->ready();
    change_costs = 1;
    Part::hold_fails = false;
    auto on_cpu = [&] {
        e.reset();
        for (int i = 0; i < 640; i += Engine::MAX_ROWS) e.forward(&text[i], Engine::MAX_ROWS, 1, false);
        e.team.idle();
        return std::vector<float>(e.logits.p, e.logits + N_VOCAB);
    };
    const std::vector<float> after = on_cpu();
    r->stage = Reader::READY;
    const bool repaired = r->gather();
    printf("  the NPU refuses on the way: the reader stops, and the CPU goes on");
    verdict(refused && repaired && after == on_cpu());
    return bad;
}

// The cache must grow while the CPU or the GPU writes, and there is no graphics memory for it: the engine has to go on in memory of its own.
int npu_grow_alone(NpuBench b, const std::string& nm) {
    Engine& e = b.e;
    auto* const r = dynamic_cast<GraphReader*>(&b.r);
    if (!r || !e.writer) return 1;
    const auto t = load<int>(b.ref + "/" + nm + ".ids");
    Writer* const w = e.writer;
    int bad = 0;
    // The GPU's first token fills the cache, and before the second one the memory is gone.
    for (bool gpu : {false, true}) {
        const int rows = r->rows(), n = gpu ? rows - 1 : rows - 60, count = gpu ? 24 : 120;
        if (rows >= e.ctx || rows > (int) t.size()) {
            puts("the cache cannot grow, or the text is too short");
            return 1;
        }
        std::vector<int> text[2];
        std::vector<float> logits[2];
        bool as_planned = true, back = false;
        for (int k = 0; k < 2; ++k) { // without the memory, then with it, on the CPU
            r->clear();
            e.reset();
            if (!r->read({t.begin(), t.begin() + n}, 0) || !r->give(e, nullptr)) return 1;
            e.writer = k ? nullptr : w;
            if (!k && !gpu) graphics_room_taken = 1000;
            const Generated g = generate(e, nullptr, e.next[0], count, {.on_token = [&](int) {
                                             if (!k) graphics_room_taken = 1000;
                                             return true;
                                         }});
            graphics_room_taken = 0;
            text[k] = g.ids;
            logits[k].assign(e.logits.p, e.logits + N_VOCAB);
            if (k) continue;
            as_planned = (g.on_writer != nullptr) == gpu && r->rows() == rows && !r->shares_cache(e);
            // the memory is there again: the reader and the GPU go on from the engine's state, and now the cache grows
            e.writer = w;
            back = r->take(e) && r->rows() == rows * 2 && r->shares_cache(e) && generate(e, nullptr, 198, 8).on_writer;
        }
        e.writer = w;
        const bool ok = as_planned && back && text[0] == text[1] && logits[0] == logits[1];
        bad += !ok;
        printf("  the %s writes over the end of %d rows, without graphics memory for more: text %s, logits differ by "
               "%.6f; "
               "then the GPU %s: %s\n",
               gpu ? "GPU" : "CPU", rows, text[0] == text[1] ? "the same as with it" : "DIFFERENT",
               relative_error(logits[0].data(), logits[1].data(), N_VOCAB), back ? "goes on" : "DOES NOT GO ON",
               ok ? "as expected" : "WRONG");
    }
    return bad;
}

} // namespace tridrake::lab
