// DFlash2 drafter (5 small layers) on the engine's threads. It reads the main model's features of accepted tokens into its own cache,
// then proposes the next tokens in one pass: row 0 is the known next token, every further row a mask. Every row depends only on earlier ones.
#pragma once
#include "cpu/engine.h"

namespace tridrake {

struct Drafter {
    static constexpr int N_DRAFT_LAYER = 5;
    static constexpr int MAX_BATCH = 8;      // rows per draft pass: the known token and up to 7 guesses
    static constexpr int WINDOW = 2048;      // tokens it attends to; also how many features a prompt read must deliver
    static constexpr int DRING = 4096;       // positions kept
    static constexpr int DDIM = 128, H = 16; // width and number of heads
    static constexpr int DFF = 6144;         // inner width of the feed-forward part
    static constexpr int TOP = 16;           // candidates per row
    static constexpr int MASK = 248077;      // the mask token
    static constexpr int Q = 8 * Q8K_BYTES;  // one row in Q8_K

    Drafter(const std::string& path, Engine& engine, int shortlist);

    // Whether this file is a draft model for the model that TriDrake runs: an error text, or an empty one. Reads only the file's header.
    static std::string problem(const std::string& path);

    // `count` guesses after `next`, into guess[] and prob[]; also reads the features of the tokens accepted in the last pass
    void draft(int next, int count);
    // after a prompt pass: read its features into the cache (only the last WINDOW tokens matter)
    void inject();
    // features read by another engine: row r of layer k at f[k] + r*N_EMBD, for the tokens at positions pos.. ; tok = all tokens so far
    void inject(const float* const* f, int pos, int rows, const int* tok);
    // the drafter may only propose the first n token ids (roughly the most frequent), the special tokens and every token seen in the text; 0 = all
    void choose(int n);

    void choose_again() { choose(nshort == N_VOCAB ? 0 : nshort); } // after the engine got another text

    void reset() { have = 0; }

    void rewind(int n, size_t extra); // back to a snapshot of the engine
    void
    recall(const std::vector<int>& ids); // these extra_ids instead of the ones it has; the engine got back an old text

    // ---- for another processor that computes this model (gpu/drafts.h)
    const Model& model() const { return D; }

    void embedding(int id, float* to) const; // of the main model
    void allow(int id);                      // a token of the text: it may be proposed from now on
    // The guesses from the scores of rows 1 to `count`: those of the first `list` token ids and then of extra_ids, `wide` values per row; gates: [row][256]
    void choose_from(int next, int count, const float* scores, int wide, int list, const float* gates);

    int guess[MAX_BATCH];
    float prob[MAX_BATCH];      // the drafter's own probability of each guess
    int have = 0;               // tokens of the conversation whose features are in the cache
    std::vector<int> extra_ids; // tokens seen in the text that are not on the short list
    Buffer<f16> K, V;           // its cache: [layer][key head][position % DRING][DDIM]
    std::vector<float> lattice; // checks: every candidate and its score
    bool keep = false;

private:
    struct DraftLayer {
        const float *an, *fn, *ab, *fb; // norms before attention and feed-forward, channel weights
        const float *qn, *kn;           // query and key norms
        Mat ap, fp, q, k, v, o, g, u, d;
    } L[N_DRAFT_LAYER];

    struct Best {
        float v[TOP];
        int id[TOP];
        int count;
        float low;

        void clear() {
            count = 0;
            low = -INFINITY;
        }

        void add(float x, int i) {
            if (count == TOP && (x < low || (x == low && i > id[TOP - 1]))) return;
            int j = count < TOP ? count++ : TOP - 1;
            while (j > 0 && (v[j - 1] < x || (v[j - 1] == x && id[j - 1] > i))) {
                v[j] = v[j - 1];
                id[j] = id[j - 1];
                --j;
            }
            v[j] = x;
            id[j] = i;
            if (count == TOP) low = v[TOP - 1];
        }
    };

    void work(); // lets the engine's threads run job()
    void job(Me& me);
    void norm_quant(int r, const float* src, const float* w);
    void quant(int r);
    void conv(float* a, const float* cb, int side);
    void store(int l, int p, float* k, const RopeN<64>& ro);
    void attend(int l, int hd, int r);
    void pick();

    Model D;
    Engine& e;
    Mat fc, sh, sp, sn, xhead; // feature projection; selector: hidden, predecessor, successor; output head
    const float *encn, *outn;
    Buffer<float> g, kv, h, x, dyn, q, kb, t, ff, gate;
    Buffer<uint8_t> gq, xq, fq, xrows, head_in; // head_in: the last xq in Q8_0, if the output head wants that
    std::vector<uint8_t> in;
    int nshort = N_VOCAB;
    int ip = 0, IR = 0, B = 0, dpos = 0,
        anchor = 0; // features: first position, rows; guesses: rows, first position, known token
    RopeN<64> rope[Engine::MAX_ROWS], drope[MAX_BATCH];
    Best best[Team::MAXT][MAX_BATCH];
};

} // namespace tridrake
