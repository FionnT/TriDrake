// Steps of a few tokens through all layers on the GPU, for writing. The graph of the reader (accel/graph.h) is made for batches of hundreds of tokens:
// it needs 3,400 small GPU programs and takes 165 ms for two tokens. Here every program (writer.cl) does a whole piece of a layer.
//
// Weights, cache and state are the reader's, in memory that both processors see. A step may hold wrong guesses: commit() says how many of its
// tokens count, and what the others have changed is overwritten by the next step.
#pragma once
#include "accel/state.h"
#include "accel/weights.h"
#include "gpu/programs.h"
#include "model/pictures.h"
#include <set>
#include <functional>

namespace tridrake {

class GpuSteps {
public:
    static constexpr int MOST = Programs::MOST; // tokens in a step: the known one and six guesses
    // As in writer.cl: tokens from one state of the DeltaNet layers in memory to the next, positions for which their updates are kept, and the numbers
    // that each token of a step needs for a state
    static constexpr int GRID = 8, KEPT = 32, TERMS = 4 + 2 * KEPT;
    static constexpr int FEATURES = 5;

    GpuSteps(const DeviceWeights& weights, DeviceState& state, int first_layer = 0)
        : first(first_layer), W(weights), S(state) {}

    const int first;

    float* boundary() { return streams; }

    // These return an error text, or nullptr.
    const char* open(ggml_backend_dev_t device);

    void moved() { P.moved(); } // the cache lies elsewhere or has another size; its contents are the same

    // The weights of layers [from, to) are given back for a while. No step in between. returned: they are here again, at another place
    void leaving(int from, int to);
    const char* returned();

    void wake();        // any small job, so that the GPU does not sleep
    void start(int n);  // the reader's state is that of n tokens
    const char* stop(); // the reader's state is again that of all tokens

    // The next k tokens. The caller has filled in their rows of the embedding table. The n-gram table's rows are needed one layer later: rows() fetches
    // them while the GPU is working already.
    const char* run(int k, const Positions& where, const std::function<void()>& rows = {},
                    const std::function<void()>& overlap = {});
    void commit(int k); // the first k tokens of the last step were right

    float *embedding = nullptr, *ngram = nullptr; // [MOST][N_EMBD]

    const float* logits(int row) const { return out + size_t(row) * N_VOCAB; }

    int best(int row) const; // the token with the highest of them

    // what the drafter reads: the mixed streams that enter layer 20 + 4 k
    const float* features(int k, int row) const { return mixed + (size_t(k) * MOST + row) * N_EMBD; }

    int n = 0;                       // tokens
    double send_ms = 0, wait_ms = 0; // of the last step: giving the GPU its work, and waiting for the end
    int programs = 0;                // that it ran

    // for the draft model, which works on the same results
    Programs P;

    const Programs::Sequence& sequence_of(int tokens) const { return steps[tokens]; }

    const float* features_memory() const { return mixed; } // [FEATURES][MOST][N_EMBD]

    const int* experts(int layer) const {
        return ids + size_t(layer) * MOST * N_ACTIVE;
    } // of the last step, [row][N_ACTIVE]

    std::pair<Programs::Image, int> head() const; // the output head's weights, and the texel where they begin

private:
    enum When {
        ALWAYS,
        NGRAM,
        CHOOSING,
        SCORING
    }; // NGRAM: reads the table's rows. The last two only if there are more blocks than a token attends to

    static constexpr int PIECES = 10; // of the vocabulary, for best()

    // The formats of the weights, as options for the compiler of writer.cl: 8 bits first, if there are both. lines: the programs for the experts
    std::vector<std::string> formats(std::string& lines);
    const char* program(const std::string& name); // the same text for as long as this object lives
    void sequence(int tokens);

    const DeviceWeights& W;

    struct Gone {
        int layer;
        const uint8_t* was;
        size_t bytes;
    };

    std::vector<Gone> gone; // see leaving()
    DeviceState& S;
    Programs::Sequence steps[MOST + 1], settle; // of a step of so many tokens; what stop() does

    std::set<int> forms; // of the matrices outside the experts: DENSE in writer.cl
    int bits_of(const ggml_tensor* tiles) const;
    int form_of(const ggml_tensor* t) const;
    bool halved = false;
    uint16_t* routers = nullptr; // the router's weights in 16 bits, [layer][expert][N_EMBD], if that is exact
    std::set<std::string> names;
    int origin = 0; // tokens where the GPU began
    int held =
        0; // the DeltaNet states in memory are those of so many tokens more; the updates since then lie in ks, ds and as
    int* now = nullptr;
    float *angles = nullptr, *block_angles = nullptr, *out = nullptr, *mixed = nullptr;
    float *ring = nullptr, *ngram_ring = nullptr, *index_ring = nullptr;
    // working memory, see writer.cl
    float *streams, *hd, *hs, *parts, *norm, *ld, *x, *xd, *xs, *inject, *y, *z, *ba, *q, *terms, *ks, *ds, *as, *od,
        *os, *scores, *shared_weight, *share, *ed, *es, *qg, *kv, *iq, *ik, *fits, *top, *sums, *shares, *fit,
        *ngram_in, *gated;
    uint32_t *hq, *lq, *xq, *oq, *eq;
    uint16_t* iq16;
    float* piece_value;
    int *ids, *picks, *work, *piece_best;
};

} // namespace tridrake
