#include "gpu/writer.h"
#include "base/clock.h"
#include "base/options.h"
#include "base/cores.h"
#include "base/windows.h"
#include "math/blocks.h"
#include "model/ngram.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace tridrake {

void GpuWriter::rest() {
    if (core) SetThreadAffinityMask(GetCurrentThread(), core);
    core = 0;
    awake.reset();
}

// In the shared cache only rows of this answer are in doubt, and the CPU computes those again. It takes the older ones along into memory of its own. The
// reader works in the shared memory too, so it must not be used any more. Its state stays as it is: the GPU may still be writing there.
void GpuWriter::leave_the_gpu(Engine& e) {
    fputs("the GPU does not say whether it has stopped. Until TriDrake is started again the CPU does everything\n",
          stderr);
    e.team.idle();
    e.more_rows = nullptr;
    if (reader.shares_cache(e)) e.cache.leave(e.ctx);
    reader.stage = Reader::FAILED;
    reader.seen.clear();
}

bool GpuWriter::fail(Engine& e, const char* what) {
    rest();
    ++failures;
    Programs& P = part.steps()->P;
    const std::string more = P.log;
    given_up = given_up || (P.err && !P.on_purpose);
    // The CPU goes on in the same memory. Programs from before the error must not write there any more.
    const bool stopped = P.drain();
    if (split_engine) {
        // generate() replays accepted tokens from the beginning of this answer.
        auto history = split_engine->history;
        split_engine->load(initial);
        split_engine->history = std::move(history);
        split_engine = nullptr;
        initial = {};
    }
    fprintf(stderr, "writing on the GPU: %s %s; the CPU goes on\n", what, more.c_str());
    if (stopped)
        reader.clear();
    else
        leave_the_gpu(e);
    return false;
}

void GpuWriter::wake() {
    if (given_up || !reader.ready() || !part.steps())
        return; // in this order: ready() is what makes the start-up's results visible to this thread
    Session::Use gpu(part.lock());
    if (!part.trouble()) part.steps()->wake();
}

bool GpuWriter::begin(Engine& e) {
    if (!reader.ready() || !part.steps() || given_up || e.n < 1) return false;
    if (const char* what = part.trouble()) {
        fprintf(stderr, "GPU: %s. The CPU writes\n", what);
        return false;
    }
    if (!reader.gather()) return false; // after a long text the NPU still has layers that the GPU needs now
    Session::Use use(reader.session), gpu(part.lock());
    if (!reader.holds(e) && !reader.take(e)) return false;
    if (const Programs& P = part.steps()->P; P.err) { // since the last answer, for example when the cache moved
        fprintf(stderr, "GPU: %s %s. The CPU writes\n", P.err, P.log.c_str());
        given_up = !P.on_purpose;
        return false;
    }
    part.steps()->start(e.n);
    drafting = false;
    proposed_at = -1;
    pipeline = part.cpu_prefix && pipeline_requested() && e.where.plain();
    predicted.clear();
    proposed.clear();
    attempts = hits = reused_rows = 0;
    ahead_ms = 0;
    ahead.wait(); // it may still be writing for a pass that never came
    ahead_of = -1;
    // Keep the engine thread on its fast core for a CPU prefix. Submission alone can use a helper.
    if (part.cpu_prefix) {
        e.settle();
        initial = e.save();
        split_engine = &e;
    } else
        core = SetThreadAffinityMask(GetCurrentThread(), cores().helpers);
    awake.emplace();
    rows_ms = send_ms = wait_ms = features_ms = drafts_ms = drafts_wait_ms = 0;
    passes = draft_calls = 0;
    cpu_drafts = false;
    return true;
}

void GpuWriter::predict(const int* tokens, int count) {
    if (pipeline && count > 0 && count <= most()) predicted.assign(tokens, tokens + count);
}

int GpuWriter::reuse(int next, int* tokens, int limit) const {
    if (!pipeline || proposed.empty() || proposed.front() != next) return 0;
    const int rows = std::min(limit, int(proposed.size()));
    std::copy_n(proposed.begin(), rows, tokens);
    return rows;
}

void GpuWriter::keep_features(Engine& e, int rows) {
    const GpuSteps& s = *part.steps();
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < GpuSteps::FEATURES; ++k)
            for (int b = 0; b < N_EMBD / 256; ++b)
                q8k(s.features(k, r) + b * 256,
                    e.features + ((size_t(r) * GpuSteps::FEATURES + k) * (N_EMBD / 256) + b) * Q8K_BYTES);
}

bool GpuWriter::pass(Engine& e, const int* tokens, int rows) {
    e.reach(e.n + rows); // before the lock, because the NPU may have to give something back for it
    if (!reader.ready() || e.n + rows > reader.rows()) return fail(e, "there is no room for a longer text");
    Session::Use gpu(part.lock());
    GpuSteps& s = *part.steps();
    if (fail_after == passes) return fail(e, "broken on purpose, for a test");
    const double t0 = now_ms();
    // the n-gram rows of a token depend on the two before it
    const int before = std::min(e.n, 2);
    std::vector<int> text(e.history.end() - before, e.history.end());
    text.insert(text.end(), tokens, tokens + rows);
    std::function<void()> overlap;
    if (s.first) {
        if (proposed_at == e.n && int(proposed.size()) >= rows && std::equal(tokens, tokens + rows, proposed.begin())) {
            // preview() left the pending updates on the side activated by commit().
            memcpy(e.delta_state.p, proposed_delta.p, proposed_delta.n * sizeof(float));
            e.passed(tokens, rows);
            ++hits;
            reused_rows += rows;
        } else {
            e.forward(tokens, rows, 0, true, s.first);
            e.team.idle();
        }
        proposed.clear();
        if (!predicted.empty() && e.n + rows + int(predicted.size()) <= std::min(reader.rows(), e.ctx)) {
            overlap = [&] {
                const double start = now_ms();
                e.preview(predicted.data(), int(predicted.size()), s.first, proposed_delta);
                proposed_at = e.n + rows;
                proposed.swap(predicted);
                ++attempts;
                ahead_ms += now_ms() - start;
            };
        }
        memcpy(s.boundary(), e.streams.p, size_t(rows) * N_STREAM * N_EMBD * sizeof(float));
    } else {
        for (int r = 0; r < rows; ++r) M.embedding(tokens[r], s.embedding + size_t(r) * N_EMBD);
    }
    const double t1 = now_ms();
    double table_ms = 0;
    const char* const what = s.run(
        rows, e.where,
        [&] {
            const double t = now_ms();
            const int have = ahead_of == e.n ? 1 : 0;
            ngram_rows(M, text.data(), before + have, rows - have, s.ngram + have * N_EMBD);
            ahead.wait();
            table_ms = now_ms() - t;
        },
        overlap);
    predicted.clear();
    ahead_of = -1;
    if (what) return fail(e, what);
    // the two signs that GPU and NPU have too little memory
    if (const char* why = part.trouble()) return fail(e, why);
    for (int r = 0; r < rows; ++r)
        if (const int t = s.best(r); t < 0 || t >= N_VOCAB || !std::isfinite(s.logits(r)[t]))
            return fail(e, "it computes nonsense");
    e.passed(tokens, rows);
    const double t2 = now_ms();
    if (e.capture && !drafting) keep_features(e, rows);
    rows_ms += t1 - t0 + table_ms;
    send_ms += s.send_ms - table_ms;
    wait_ms += s.wait_ms;
    features_ms += now_ms() - t2;
    ++passes;
    return true;
}

void GpuWriter::commit(Engine& e, int k) {
    part.steps()->commit(k);
    if (e.n + k != proposed_at) proposed.clear();
    if (part.cpu_prefix)
        e.commit(k);
    else
        e.accepted(k);
}

void GpuWriter::prepare(Drafter& d) {
    // ready() first, as in wake(). If the start-up is not over, generate() calls this again before the first answer that the GPU writes.
    if (drafts || no_drafts || !reader.ready() || !part.steps()) return;
    Session::Use gpu(part.lock());
    drafts = std::make_unique<GpuDrafts>(*part.steps(), d);
    if (const char* what = drafts->open()) {
        fprintf(stderr, "drafts on the GPU: %s %s; the CPU makes them\n", what, part.steps()->P.log.c_str());
        draft_failures += part.steps()->P.err != nullptr; // an unknown format of the file is no failure
        no_drafts = true;
        part.steps()->P.drain(); // the main model's programs are still good
    }
}

void GpuWriter::drafts_failed(Engine& e, Drafter& d, const char* what, int had) {
    Programs& P = part.steps()->P;
    fprintf(stderr, "drafts on the GPU: %s %s; the CPU makes them\n", what, P.log.c_str());
    ++draft_failures;
    if (fail_draft_after < 0 && !P.on_purpose) no_drafts = true; // a test goes on with the next answer
    cpu_drafts = true;
    drafting = false;
    // Nothing must write any more into the memory that is read here. If the GPU does not say that it has stopped, the draft model goes on with what it had
    // before the GPU took over: then the next pass fails too, and with that the CPU reads this answer again, for the draft model as well (generate.cpp).
    if (P.drain()) drafts->stop();
    // Until now only the GPU has read the features of the last pass. The CPU reads them again, and with that writes over whatever the failed step left. The
    // draft model's programs do not write there.
    d.have = had;
    if (e.capture && had < e.n) keep_features(e, e.n - e.pos);
}

bool GpuWriter::draft(Engine& e, Drafter& d, int next, int count) {
    prepare(d);
    if (no_drafts || cpu_drafts) return false;
    Session::Use gpu(part.lock());
    if (!drafting) {
        if (!count || d.have < e.n) return false; // the last pass's features are in the engine
        drafts->start();
        drafting = true;
    }
    const double t0 = now_ms();
    if (count && !part.cpu_prefix) { // the next token's rows of the n-gram table come meanwhile
        const int before = std::min(e.n, 2);
        std::vector<int> text(e.history.end() - before, e.history.end());
        text.push_back(next);
        ahead.start(std::move(text), part.steps()->ngram);
        ahead_of = e.n;
    }
    const int had = d.have;
    const char* what = drafts->run(e, next, count);
    if (draft_calls++ == fail_draft_after) what = "broken on purpose, for a test";
    drafts_ms += now_ms() - t0;
    drafts_wait_ms += drafts->wait_ms;
    if (what) {
        drafts_failed(e, d, what, had);
        return false;
    }
    if (!count) {
        drafts->stop();
        drafting = false;
    }
    return true;
}

bool GpuWriter::keep_up(Engine& e, Drafter& d) {
    if (!drafting) return false;
    Session::Use gpu(part.lock());
    const int had = d.have;
    const char* what = drafts->run(e, 0, 0);
    if (draft_calls++ == fail_draft_after) what = "broken on purpose, for a test";
    if (!what) return true;
    drafts_failed(e, d, what, had);
    return false; // so the drafter does it itself
}

bool GpuWriter::end(Engine& e) {
    rest();
    if (pipeline && getenv("TRIDRAKE_TRACE") && passes)
        fprintf(stderr, "  pipeline: %d attempts, %d hits, %d rows reused, %.2f ms CPU lookahead total\n", attempts,
                hits, reused_rows, ahead_ms);
    if (getenv("TRIDRAKE_TRACE") && passes)
        fprintf(stderr,
                "  GPU, ms per pass: rows %.1f, sending %.1f, waiting %.1f, features %.1f, drafts %.1f (waiting %.1f); "
                "%d passes\n",
                rows_ms / passes, send_ms / passes, wait_ms / passes, features_ms / passes, drafts_ms / passes,
                drafts_wait_ms / passes, passes);
    Session::Use use(reader.session), gpu(part.lock());
    if (const char* what = part.steps()->stop()) return fail(e, what);
    if (part.cpu_prefix && !reader.take_prefix(e, part.cpu_prefix)) return fail(e, "prefix transfer failed");
    if (!reader.give_back(e)) return fail(e, "the state did not come back");
    split_engine = nullptr;
    initial = {};
    return true;
}

} // namespace tridrake
