// Reads a prompt, or the next message of a conversation, into the engine on whichever of the CPU and the reader (NPU or GPU) gets there first.
// While the reader is still starting the CPU reads; if it becomes ready during a long read and can still win, it reads the rest.
#pragma once
#include "accel/reader.h"
#include "run/shelf.h"
#include <atomic>
#include <deque>
#include <functional>
#include <string>

namespace tridrake {

struct PromptReader {
    PromptReader(Engine& e, Drafter* d, Reader* r);

    ~PromptReader() { e.cache_moves = std::move(others); }

    PromptReader(const PromptReader&) = delete;
    PromptReader& operator=(const PromptReader&) = delete;

    static constexpr double CPU_MS = 6.3; // measured: ms per token on the CPU
    // A conversation is put aside only if this many tokens would have to be read again. Fewer take less than two seconds.
    static constexpr int WORTH = 1000;
    // GiB. When memory has run short, the reader waits for this much more than it needs, or it would soon have to stop again.
    static constexpr double AGAIN = 0.25;

    Engine& e;
    Drafter* d;                               // may be nullptr
    Reader* r;                                // may be nullptr; set to nullptr when it fails
    int shortlist = 32768;                    // how many token ids the drafter may choose from
    bool reader_only = false, failed = false; // measurements: its error must not turn into a slow CPU read

    // The engine cannot forget its last tokens: the DeltaNet layers keep only one state. So if a text parts from what was read before, for
    // example because the user wants another answer, everything would have to be read again. With marks > 0 the ends of that many prompts
    // are kept as places to go back to, 85 MB each. And up to two beginnings that conversations share, see read().
    int marks = 0;
    // Conversations that wait. With shelf.most = 0, as here, a new conversation takes the place of the old one.
    Shelf shelf;
    // Called before tokens [from, end) of a text are read, if there are pictures in it: makes their vectors. Returns an error text, or an empty string.
    std::function<std::string(const std::vector<int>& text, int from)> see;
    std::string problem; // why read() returned false, if it was because of that
    // set by another thread: read() ends soon and returns false. What has been read is not lost.
    const std::atomic<bool>* stop = nullptr;
    std::function<void(int)> progress; // called while read() works: so many tokens of the text are known

    // of the last read: tokens the engine already held, tokens read by the CPU and by the reader, time
    int kept = 0, cpu = 0, fast = 0;
    const char* fast_on = ""; // the reader's name then: it may be gone by now, or work with other processors
    double ms = 0;
    bool returned = false; // the text belongs to a conversation that had been put aside
    double moving_ms = 0;  // part of `ms`: putting aside and bringing back

    // all = every token of the conversation so far. false: stopped, a picture could not be shown, or the reader failed with reader_only
    // instructions: so many tokens come before the first message. Coding tools begin every session with the same ones. If they are long, the
    // place behind them is remembered, and so is the one up to which the text equals another conversation. The next one goes on from there.
    bool read(const std::vector<int>& all, int instructions = 0);
    void before_next(); // call this for every token of the answer: makes room for the next ones
    void rest();        // call this when the answer is written

    double cpu_cost(int tokens) const { return CPU_MS * tokens; }

    double reader_cost(const std::vector<int>& all) const;

    static constexpr int SHARED = 2; // beginnings that conversations share
    // Which of `size` places goes when another one comes, of which the first `lasting` are shared beginnings? -1: none
    static int drops(int size, int lasting, int marks, bool shared);

private:
    std::function<void()> others; // what e.cache_moves was before

    // the marks, each one a beginning of the engine's text, the longest at the end
    std::deque<std::shared_ptr<const Place>> places;
    int lasting = 0; // so many of them, the first ones, are shared beginnings

    int held(const std::vector<int>& all) const; // tokens of this text that the reader need not read
    void fresh();
    void remember(bool shared);
    int in_common(const std::vector<int>& all) const; // with another conversation, in tokens
    std::deque<int> stops(const std::vector<int>& all, int instructions, int from) const;
    bool waits = false; // the reader, until there is enough memory for it
    bool reader_can(int tokens);

    bool go_back(const std::vector<int>& all); // to the last mark that this text shares with the engine's
    void change_conversation(const std::vector<int>& all);
    void put_aside(); // the engine's conversation; the engine keeps it too
};

} // namespace tridrake
