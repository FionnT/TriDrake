// One pass of Qwen4-35B-A3B over 1 to 32 tokens on the CPU, fused into about ten stages per layer.
//
// A speculative pass leaves the DeltaNet state untouched and keeps its updates, so commit(k) can accept any prefix for free.
// Whatever rows share a pass, the logits of a row are bit-identical to those of a pass on its own.
#pragma once
#include "base/buffer.h"
#include "base/team.h"
#include "cache/kv_cache.h"
#include "cpu/writer.h"
#include "math/rope.h"
#include "model/weights.h"
#include <atomic>
#include <climits>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tridrake {

// what the stages of a pass are timed under
enum Tag {
    T_EMBED,
    T_HCDOWN,
    T_HCMIX,
    T_QKV,
    T_GDN,
    T_ATT,
    T_OUT,
    T_ROUTER,
    T_EXPUP,
    T_EXPDOWN,
    T_PLE,
    T_HEAD,
    T_DFEAT,
    T_DBODY,
    T_DHEAD,
    T_COUNT
};

extern const char* const TAG_NAME[T_COUNT];

struct Engine {
    static constexpr int MAX_ROWS = 32;              // tokens per pass
    static constexpr int MAX_SPECULATIVE = 8;        // tokens per speculative pass
    static constexpr int RING = 64;                  // positions kept for the short convolutions
    static constexpr int DIM = 128;                  // width of a DeltaNet head and of an index key
    static constexpr int STATE_HEADS = 32;           // DeltaNet matrices per layer
    static constexpr int N_DELTA = 30;               // DeltaNet layers
    static constexpr int STREAM_Q8_BYTES = 34 * 256; // four streams of one token in Q8_0

    // own_cache = false: cache.attach() must follow before the first pass
    Engine(Model& model, int context, std::vector<int> cores, int qos, bool own_cache = true, int spin = 400000);
    ~Engine();

    // ---- use
    // run `rows` tokens after the committed ones; the last `logits_for` rows get logits. speculative_pass: nothing is final until commit(k)
    // In hybrid mode the last CPU layer leaves four residual streams. Only the GPU computes logits.
    void forward(const int* t, int rows, int logits_for, bool speculative_pass, int layers = N_LAYER);
    // Try the next CPU prefix, assuming the entire current pass is accepted.
    // The next pass can reuse streams and pending updates only on an exact input match.
    void preview(const int* future, int count, int layers, Buffer<float>& state);
    void commit(int k); // the first k rows of the last speculative pass were right
    void reset();       // an empty conversation
    void settle(
        int layers =
            N_LAYER); // applies what commit() accepted and the next pass would apply first; afterwards the state below is complete

    // a snapshot after a finished (not speculative) pass. Keys and values are not copied: later tokens only write behind them.
    struct Snap {
        int n = 0;
        std::vector<float> delta_state, conv_ring, ngram_ring, index_raw;
    };

    Snap save() const;
    void load(const Snap& s);

    Model& M;
    Team team;

    int room() const { return ctx - n; } // tokens that still fit

    int ctx, n = 0;           // capacity in tokens; committed tokens
    std::vector<int> history; // the committed tokens
    Positions where;          // their rotary positions, and those of words that follow
    int wrote_from = INT_MAX; // the first cache row written since the NPU last wrote the cache; Reader sets it back
    int R = 0, pos = 0;       // rows of the last pass, position of its first row
    int tokens[MAX_ROWS];     // its tokens
    Buffer<float> logits;     // N_VOCAB per row that asked for them
    int next[MAX_ROWS];       // the most probable token of those rows, and its logit
    float nextv[MAX_ROWS];

    // ---- state of the conversation. Another engine that read a prompt fills it and then calls taken() with all tokens so far.
    Buffer<float> delta_state;           // [N_DELTA][STATE_HEADS][DIM][DIM]
    Buffer<float> conv_ring, ngram_ring; // [layer][position % RING][8192], [position % RING][8192]
    Buffer<float> index_raw;             // [sparse layer][position % RING][DIM]: index keys before pooling
    Buffer<f16> index_pool;              // [sparse layer][block][DIM]: index keys of finished blocks
    KvCache cache;                       // keys and values

    void pool_key(int a, int block, const float* sum); // the index key of a block from the sum of its four raw keys
    void taken(const int* t, int count);

    // Makes sure that the cache has so many rows, `ctx` at most. One that a reader lends may begin small and grow (GraphReader::make_room).
    // Call it before writing into rows; forward() does.
    void reach(int rows);
    // Asks the lender for more. false: he has none, and does not count on this engine any more. It then goes on in memory of its own.
    std::function<bool(int rows)> more_rows;
    // Called before the cache moves into other memory, for whoever has rows there beyond this conversation: only its own come along.
    std::function<void()> cache_moves;

    // ---- another processor writes in the engine's place
    Writer* writer = nullptr;            // generate() uses it if it can
    void passed(const int* t, int rows); // it has computed a speculative pass, and filled `features` if they are wanted
    void accepted(int k);                // the first k rows were right

    // ---- work for the drafter: the engine's threads run this instead of a pass; returns when it is done
    void side_job(const std::function<void(Me&)>& job);
    // The scores of what follows, from the streams behind the last layer that another processor has computed: x [rows][N_STREAM][N_EMBD], out
    // [rows][N_VOCAB]. The last pass's streams and scores are gone afterwards.
    void score(const float* x, int rows, float* out);
    bool capture = false;     // keep the features below in the next passes
    Buffer<uint8_t> features; // mixed attention input of layers 20, 24, 28, 32 and 36 per row, Q8_K

    // ---- checks and measurements
    std::function<void(const char*, int, const float*, int)> tap; // tap(name, layer, data, floats per row)
    Buffer<float> streams;                                        // residual streams [row][stream][N_EMBD]
    bool reseed = false;                                          // the tap replaced the streams with reference values

    uint64_t rescans = 0;                  // how often the floor of the block search was too high
    uint64_t io_t[5] = {}, io_sum[4] = {}; // n-gram reads: asked, awake, pages ready, rows converted, first needed
    void pretend(int t);                   // speed tests only: t tokens of random keys and values are already there

    // shared with the drafter's stages
    std::atomic<uint8_t> pair_done[8192 / 8],
        block_done[MAX_ROWS * N_ACTIVE * 2 + 64]; // units finished per block; the last one quantizes it

private:
    enum { Q80 = 1, Q8K = 2, BF = 4, FEAT = 8 }; // forms of the mixed streams that the next stage needs

    // one pass, run by every thread
    void pass(Me& me);
    void mixin(Me& me, const Mat& down, const Mat& up, const float* nw, int kinds, int r0, int l);
    void out_stage(Me& me, const Mat& out, const float* nw, bool quant, const char* name, int l);
    void deltanet(Me& me, int l);
    void catch_up(float* s, int g, int h, int j, int r) const;
    void attention(Me& me, int l);
    void experts(Me& me, int l, const float* nw, bool quant);
    void ngram_layer(Me& me);
    // residual streams
    void combine(int i0, const float (*o)[16], const float* nw, bool quant);
    void sumup(const float* nw, bool quant);
    void quant_block(int r, int c, int b, const float* nw);
    void seal(int r);
    void seal(int r, int c);
    // n-gram rows, read by a thread of its own on the efficiency cores
    void hash(int r);
    void fetch();
    void ring_bell();
    void wait_rows();

    // updates of the last speculative pass that commit() accepted but no pass has applied yet: keys, deltas, decays.
    // Two sides: one being applied, one being written.
    Buffer<float> pend_key[2], pend_delta[2], pend_decay[2];
    int side = 0, n_pending = 0, pass_layers = N_LAYER;

    int n_logits = 0;
    bool speculative = false;
    const std::function<void(Me&)>* other = nullptr; // the side job, while one runs
    uint32_t passes = 0;
    uint32_t heads = 0; // how often scores were computed
    void head(Me& me);  // the scores of the last n_logits rows from their streams
    Rope rope[MAX_ROWS];

    // the streams in Q8_0 form for the next layer, and the unrounded step of every block
    Buffer<float> stream_step;
    Buffer<uint8_t> streams_q8;
    float scale[MAX_ROWS][N_STREAM];               // 1 / root mean square of a stream
    float psum[128][MAX_ROWS][N_STREAM];           // sums of squares, per unit of work
    float hc_out[MAX_ROWS][N_LOW / 64 * N_STREAM]; // how much of a layer's output goes to each stream
    Buffer<float> hc_low;
    Buffer<uint8_t> hc_low_q8;
    // the mix of the streams that a layer reads
    Buffer<float> mixed, mixed_bf16;
    Buffer<uint8_t> mixed_q80, mixed_q8k;
    // mixers: projections, gates, index queries and keys; sq holds queries first and head outputs later
    Buffer<float> qkv, gate_z, beta_alpha, sq, sk, siq, sik;
    Buffer<f16> siq16;
    Buffer<uint8_t> out_q80;
    float beta[MAX_ROWS][STATE_HEADS], decay[MAX_ROWS][STATE_HEADS];
    // block search: every thread's candidates, the picks per row, and a floor taken from the previous token
    std::vector<std::pair<float, int>> candidates[Team::MAXT][MAX_ROWS], merged;
    std::vector<int> picks[MAX_ROWS];
    float pick_floor[N_SPARSE] = {};

    // experts used in this layer, each with the rows that want it
    struct UsedExpert {
        int id, m;
        int row[MAX_ROWS], slot[MAX_ROWS];
    };

    UsedExpert used_experts[MAX_ROWS * N_ACTIVE];
    int n_used = 0;
    float shared_gate[MAX_ROWS], expert_weight[MAX_ROWS][N_ACTIVE];
    Buffer<float> router_logits, expert_h, shared_h;
    Buffer<uint8_t> qh, shared_h_q80; // qh: expert_h in Q8_K
    // n-gram layer
    Buffer<float> ngram_rows, ngram_out;
    Buffer<uint8_t> ngram_file; // the same rows as in the file
    int64_t ngram_id[MAX_ROWS * 16];
    std::thread io;
    std::atomic<uint32_t> io_want{0}, io_ready{0}, io_bell{0};
    std::atomic<int> io_sleepers{0};
    std::atomic<bool> quit{false};

    Buffer<float> tap_row;
};

} // namespace tridrake
