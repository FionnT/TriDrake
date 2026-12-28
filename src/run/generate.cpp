#include "run/generate.h"
#include "draft/copies.h"
#include <algorithm>

namespace tridrake {

// The writer has failed. The engine has the state of the first `from` tokens and reads the others again. false: it cannot, and has forgotten everything.
static bool catch_up(Engine& e, Drafter* d, int from) {
    const std::vector<int> text = e.history;
    e.taken(text.data(), from);
    e.M.rows_missing = false; // that was the writer's pass
    for (int i = from, k; i < (int) text.size(); i += k) {
        k = std::min(Engine::MAX_ROWS, (int) text.size() - i);
        e.forward(&text[i], k, 0, false);
        if (e.M.rows_missing.exchange(false)) {
            e.reset();
            if (d) d->reset();
            return false;
        }
        if (d) d->inject();
    }
    return true;
}

Generated generate(Engine& e, Drafter* d, int next, int count, const GenerateOptions& o) {
    Generated r;
    e.capture = d != nullptr;
    const int from = e.n;
    Writer* w = e.writer && e.writer->begin(e) ? e.writer : nullptr;
    r.on_writer = w;
    if (w && d) w->prepare(*d);
    auto choose = [&](int row) {
        if (o.choose) return o.choose(w ? w->scores(row) : e.logits + size_t(row) * N_VOCAB);
        return w ? w->best(row) : e.next[row];
    };
    const double t0 = now_ms();
    const bool copies = o.copy == GenerateOptions::ALWAYS || (o.copy == GenerateOptions::WITH_DRAFTS && d);
    Copies text;
    bool more = true;
    while (more && (int) r.ids.size() < count && e.room() > 0) {
        int in[Engine::MAX_SPECULATIVE] = {next}, k = 1; // the known token, then guesses
        const DraftPolicy policy = o.policy ? *o.policy : w ? w->policy() : DraftPolicy();
        const int most = w ? std::min(policy.most, w->most() - 1) : policy.most;
        const int left = std::min(count - 1 - (int) r.ids.size(), e.room() - 1), room = d ? std::min(most, left) : 0;
        const double t1 = now_ms();
        const int reused = w && room && !o.calibration ? w->reuse(next, in, room + 1) : 0;
        bool copied = false;
        if (reused) k = reused;
        if (!reused && copies && left > 0) {
            text.follow(e.history);
            k += text.guess(next, std::min(left, (w ? w->most() : Engine::MAX_SPECULATIVE) - 1), in + 1);
            copied = k > 1;
        }
        if (copied) ++r.copied;
        if (copied || reused || !room) {
            // The draft model must not miss the last tokens, although it is not asked this time: the features of older passes are gone.
            if (d && d->have < e.n && !(w && w->keep_up(e, *d))) d->inject();
        } else {
            if (!w || !w->draft(e, *d, next, room)) d->draft(next, room);
            float p = 1;
            for (int j = 0; j < room; ++j) {
                p *= d->prob[j];
                if (p < policy.sure) break;
                in[k++] = d->guess[j];
            }
            // k includes the known token. Guess k-1 is the first unused prediction.
            if (o.lookahead && w && !o.calibration && k < room && d->prob[k - 1] >= 0.35f)
                w->predict(d->guess + k - 1, std::min(3, room - k + 1));
        }
        const double t2 = now_ms();
        r.draft_ms += t2 - t1;
        if (w && !w->pass(e, in, k)) {
            w = nullptr;
            r.failed = !catch_up(e, d, from);
            if (r.failed) break;
        }
        if (!w) e.forward(in, k, k, true);
        if (e.M.rows_missing.exchange(false)) {
            r.failed = true; // none of this pass's tokens count
            if (w)
                w->commit(e, 0);
            else
                e.commit(0);
            break;
        }
        // a guess is right if it is the very token that would have been chosen after the ones before it
        int right = 1;
        next = choose(0);
        while (right < k && next == in[right]) next = choose(right++);
        if (copied) text.result(right - 1);
        if (o.calibration && !copied && !reused) {
            float p = 1;
            for (int j = 1; j < k; ++j) {
                p *= d->prob[j - 1];
                o.calibration->push_back({p, j < right});
            }
        }
        r.kept += right - 1;
        r.guessed += k - 1;
        ++r.passes;
        if (w) ++r.by_writer;
        if (o.on_token)
            for (int j = 0; j < right && more; ++j)
                if (!o.on_token(in[j])) {
                    more = false;
                    right = j + 1;
                }
        r.ids.insert(r.ids.end(), in, in + right);
        if (w)
            w->commit(e, right);
        else
            e.commit(right);
        r.check_ms += now_ms() - t2;
    }
    r.ms = now_ms() - t0;
    if (w) {
        // the last pass's features, before the engine forgets that pass
        if (d && !w->draft(e, *d, 0, 0) && d->have < e.n) d->inject();
        if (!w->end(e) && !catch_up(e, d, from)) r.failed = true;
    }
    e.team.idle();
    return r;
}

} // namespace tridrake
