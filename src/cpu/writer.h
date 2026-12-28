// Another processor that computes the passes while an answer is written, in the place of the engine's threads. Between two answers the engine has the
// state, as always.
#pragma once

namespace tridrake {

struct Engine;
struct Drafter;

// How many guesses of the draft model are worth checking
struct DraftPolicy {
    int most = 4;      // guesses per pass at most
    float sure = 0.4f; // keep a guess only while the product of the drafter's probabilities stays above this
};

class Writer {
public:
    explicit Writer(const char* name) : name(name) {}

    virtual ~Writer() = default;

    // An answer is about to begin: the processor should not sleep then. Called while the engine reads a text.
    virtual void wake() {}

    // Takes over from the engine. false: not now, the engine writes itself.
    virtual bool begin(Engine& e) = 0;

    // As Engine::forward(tokens, rows, rows, true), but the scores are in scores(). false: it failed. The engine then has the state of begin() and
    // knows the tokens since then: it has to compute them again.
    // Unused guesses for the next pass. None become visible until the GPU verifies them.
    virtual void predict(const int*, int) {}

    virtual int reuse(int, int*, int) const { return 0; }

    virtual bool pass(Engine& e, const int* tokens, int rows) = 0;
    virtual const float* scores(int row) const = 0; // N_VOCAB of them
    virtual int best(int row) const = 0;            // the token with the highest one, the first of equals
    virtual void commit(Engine& e, int k) = 0;      // as Engine::commit
    // The engine gets the state back. false: as with pass().
    virtual bool end(Engine& e) = 0;

    virtual int most() const = 0; // rows in a pass

    virtual DraftPolicy policy() const { return {}; } // what suits this processor

    // Loads the draft model, if draft() is to use it. Only the first call does anything.
    virtual void prepare(Drafter&) {}

    // As Drafter::draft, between commit() and the next pass: count guesses. false: the drafter does it itself; then the features of the last pass must be
    // in the engine.
    virtual bool draft(Engine&, Drafter&, int /*next*/, int /*count*/) { return false; }

    // Between commit() and a pass whose guesses do not come from draft(): the draft model reads the features of the last pass all the same. false: the
    // drafter does it itself, as above.
    virtual bool keep_up(Engine&, Drafter&) { return false; }

    const char* const name;    // of the processor
    int fail_after = -1;       // tests: the pass after so many others fails
    int fail_draft_after = -1; // the same for the draft model
    int failures = 0;          // so often it has failed in the middle of an answer
    int draft_failures = 0;    // so often the draft model has failed on this processor

    // Tests: of the programs that the processor gets from now on, the one after so many others fails, in the middle of a pass. lost: and then nobody can
    // tell any more whether the processor has stopped.
    virtual void fail_program(int /*after*/, bool /*lost*/ = false) {}

    virtual int unfinished() const { return 0; } // tests: programs that may still be running
};

} // namespace tridrake
