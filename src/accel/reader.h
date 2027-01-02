// The NPU or the GPU as prompt reader. It reads a text in batches, then the CPU engine goes on from its state: keys and values in place, the
// small rest as a copy. The CPU uses the reader's copy of the experts, so the weights exist once.
//
// Two versions: GraphReader runs our own graph, on the NPU, the GPU or both (docs/NPU.md, docs/GPU.md), LlamaReader llama.cpp's on the NPU.
#pragma once
#include "draft/drafter.h"
#include "accel/device.h"
#include "accel/session.h"
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tridrake {

class Reader {
public:
    static constexpr int FEATURES = 5; // the drafter reads the mixed streams that enter layers 20, 24, 28, 32 and 36

    static constexpr int feature_layer(int k) { return 20 + 4 * k; }

    explicit Reader(const char* name) : name(name) {}

    virtual ~Reader() = default; // the versions close() themselves

    const char* name; // of the processor, or of both

    // What a read costs, to choose between this reader and the CPU: a fixed part (one batch, hand-over, drafter), then ms per token.
    struct Cost {
        double start, token;
    };

    virtual Cost cost() const = 0;

    // Start-up in two parts. open(): load the weights, make the experts' tiles and share them, after which the CPU engine can work.
    // Then, on a thread of its own, the first batch, in which the driver maps all 26 GB to the device (on the NPU 5 to 40 s in Windows' kernel,
    // on one thread).
    // The CPU only reads the weights, so both can go on at once.
    virtual bool open(const char* path, int ctx, Model& M) = 0;
    virtual void close() = 0;

    bool ready() const { return stage.load(std::memory_order_acquire) == READY; }

    // The reader cannot be skipped for a short text yet: it still has to lay something out that the engine writes with (StreamReader's
    // images, which are also the CPU's tiles for the shifted-in layers). Without a read the engine would compute those layers from
    // tiles it does not have. True only until the first read has gone through.
    virtual bool needs_warmup() const { return false; }

    bool wait(); // until the start-up is over; false if it failed
    // The program is being left from another thread (base/leave.h): waits until the start-up and a read that is under way are over, and keeps the
    // processors for the calling thread. close() may follow.
    virtual void halt();
    // the mapping gets a fast core while the engine rests and steps aside while it works
    void engine_works(bool yes);

    // How many tokens of this text the reader need not read again: all it has seen, or none. None too if the engine has meanwhile put another text
    // into the shared rows, which happens when a new conversation starts on the CPU.
    // During the start-up another thread is at work with `seen`.
    int known(const std::vector<int>& all) const {
        return ready() ? known(seen, all, user ? user->wrote_from : INT_MAX) : 0;
    }

    static int known(const std::vector<int>& seen, const std::vector<int>& all, int overwritten_from);

    // read the tokens after those already known; keep the draft features of the last `want` tokens
    bool read(const std::vector<int>& all, int want);
    // copy the state into the engine (and the draft features into the drafter)
    virtual bool give(Engine& e, Drafter* d) = 0;

    // The same after a read that ended early because memory ran short: the state after the tokens in `seen`, from which the engine reads on. Only our own
    // graph can do this.
    virtual bool give_unfinished(Engine&, Drafter*) { return false; }

    // Why there is not enough memory now to read a text of so many tokens; nullptr: there is. Other programs may give it back, so ask again later.
    // more: GiB that must be free besides
    virtual const char* shortage(int tokens, double more = 0);

    // The engine whose threads compute the experts, if this reader leaves those to the CPU (npu/split_part.h). It is not computing during a read
    // anyway. Before the first read
    virtual void compute_on(Engine&) {}

    // The other way round: go on from the engine's state, whoever has read or written its tokens. The engine keeps its state, so if the
    // read that follows fails, it can go on itself. Only our own graph can do this.
    virtual bool takes() const { return false; }

    virtual bool take(Engine&) { return false; }

    virtual bool sees() const { return false; } // it can read texts with pictures

    // the processor that has time for the picture encoder; nobody else may use its library without the lock
    struct Spare {
        Device device;
        Session* lock = nullptr;
        const char* name = "";
    };

    virtual Spare spare() { return {}; }

    // A long context has no room for a second cache, so there the engine works in the reader's from the start: after open(), lend it
    // before the engine's first pass.
    virtual bool lends_cache() const { return false; }

    virtual void lend_cache(Engine&) {}

    // StreamReader works together with the engine: it reads the first layers of every batch itself. Host calls this once the engine is there.
    virtual void engine_ready(Engine&) {}

    // Does read() move the engine on, too? Then its state is lost if the read fails, and the engine has to start again from nothing.
    virtual bool moves_engine() const { return false; }

    // The read is over, however it ended: a reader that computed a batch ahead of itself gives back what it did not need.
    virtual void read_finished() {}

    // How many of the first layers this reader leaves to the engine. 0: as many as Host worked out for the memory (StreamReader's prefix).
    virtual int cpu_layers_here() const { return 0; }

    // Room for a text of so many tokens, if the cache can grow. false: there is none.
    virtual bool make_room(int /*tokens*/) { return true; }

    // The same for a text that is about to be read. A cache that can grow does so along with the reading: the longer it is, the fewer layers the
    // NPU has. can_hold: will the whole text find room? room_to_read: is there room for the batch behind the first `read` tokens?
    virtual bool can_hold(int tokens) { return make_room(tokens); }

    virtual bool room_to_read(int /*read*/, int /*tokens*/) { return true; }

    // Before a text of which the first `read` tokens are there already: shares out the layers for reading it, if it is long. If the GPU writes too, it
    // needs all of them back: gather() does that, if it is necessary, before writing or when nobody waits.
    virtual bool spread(int /*read*/, int /*tokens*/) { return true; }

    virtual bool gather() { return true; }

    // The other way round, before a new text of so many tokens is read, of which nothing is in the cache: how short the cache should be then, or
    // 0 if it is better left alone. And making it that short; rows behind that are lost.
    virtual int better_size(int /*tokens*/) const { return 0; }

    virtual void shrink(int /*rows*/) {}

    bool shares_cache(const Engine& e) const { return user == &e; } // since the first give() or take()

    void give_features(
        Drafter& d) const; // the part of give() for the drafter: what it needs to know of the last tokens read
    virtual void clear() = 0;
    // checks: the logits from the reader for the tokens that follow, up to `to`; its state goes on with them
    virtual bool own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) = 0;

    enum Stage { STARTING, READY, FAILED };

    std::atomic<int> stage{STARTING};
    Session session;
    std::vector<int> seen; // the tokens in the reader's state
    std::string err;
    bool broken = false; // tests: every read fails
    // set by another thread: read() ends between two batches and returns false; `seen` then says how far it got
    const std::atomic<bool>* stop = nullptr;
    bool stopped = false;              // the last read ended that way: no error, the state is good
    bool short_of_memory = false;      // or because of a shortage(): no error either, and `seen` says what is good
    std::function<void(int)> progress; // called after every batch: so many tokens of the text have been read

    // times in ms
    double load_ms = 0, tiles_ms = 0, map_ms = 0, ready_at = 0; // start-up
    double read_ms = 0, save_ms = 0, fill_ms = 0,
           draft_ms = 0; // last read: reading, copying out, into the engine, into the drafter
    double take_ms = 0;  // last take()
    size_t bytes = 0;    // size of the state handed over
    size_t buffers = 0;  // bytes of cache and working memory
    int batch = 2048;    // tokens per batch
    // GiB of free memory below which read() gives up between two batches. Being stopped from outside in the middle of one can jam the NPU.
    double min_free = 1.5;

protected:
    // n tokens of the text from pos on; append the features of the last `features` of them to feat[]. The last token of a text needs logits.
    virtual bool step(const std::vector<int>& all, int pos, int n, int features) = 0;

    // after the last step(): waits for what it has left running; false if that failed
    virtual bool drain() { return true; }

    // How many tokens it has read, or knew: fewer than there are if it was stopped or memory ran short. -1: the state is good for nothing
    int read_batches(const std::vector<int>& all, int want);
    bool fail(const char* s);
    void failed_to_start(const char* s);
    void start_up(std::function<void()> bring_up); // on `up`

    std::thread up;
    std::mutex joining;                  // `up`: two threads may wait for it
    std::atomic<unsigned long> up_id{0}; // the thread `up`, as Windows numbers it
    std::atomic<bool> halting{false};
    std::vector<float> feat[FEATURES];
    int featn = 0;
    Engine* user = nullptr; // the engine that works in our cache
};

} // namespace tridrake
