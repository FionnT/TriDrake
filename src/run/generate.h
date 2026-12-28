// Writing: one pass per step, with drafts if there is a drafter. Drafts only change the speed: the text is exactly that of one token at a time, and with
// a random choice of tokens it follows exactly the same probabilities. That holds for the engine and for the GPU (Engine::writer), each for itself:
// they round differently, so where two words are almost equally likely they may choose different ones.
#pragma once
#include "draft/drafter.h"
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace tridrake {

struct Generated {
    std::vector<int> ids; // what the engine has read: the next message continues right after it
    double ms = 0, draft_ms = 0, check_ms = 0;
    int passes = 0, guessed = 0, kept = 0;
    int copied = 0;                    // passes whose guesses were copied from the text (draft/copies.h)
    const Writer* on_writer = nullptr; // who wrote, if not the engine
    int by_writer = 0;                 // passes that it made; if it failed, the engine made the others
    // Rows of the n-gram table could not be read (Model::rows_missing), so the answer ends too early. The engine has the state of the tokens in its
    // history, as always; if it has none, it had to forget the conversation.
    bool failed = false;
};

struct GenerateOptions {
    std::optional<DraftPolicy> policy = {}; // empty: what suits the engine, or the writer in its place

    // Where the text repeats itself, guesses are copied from it instead of drafted: by default if there is a draft model
    enum { WITH_DRAFTS, ALWAYS, NEVER } copy = WITH_DRAFTS;

    std::function<int(const float* logits)> choose =
        {};                                    // picks a token from N_VOCAB scores; empty = the most probable one
    std::function<bool(int id)> on_token = {}; // called for every token in order; false = stop after this one
    // collects how certain the drafter was of every guess, and whether it was right
    std::vector<std::pair<float, bool>>* calibration = nullptr;
    bool lookahead = true; // the lab can compare with the same writer without launching preview work
};

// Continues from the engine's current state; `next` is the first token of the answer. d may be nullptr. Ends early when the context is full.
Generated generate(Engine& e, Drafter* d, int next, int count, const GenerateOptions& o = {});

} // namespace tridrake
