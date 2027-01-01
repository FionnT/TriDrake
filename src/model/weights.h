// The weights of Qwen4-35B-A3B, memory-mapped from its GGUF files. Formats that the processors do not compute with are converted (model/formats.h).
#pragma once
#include "base/file_pieces.h"
#include "base/windows.h"
#include "gguf.h"
#include "math/tiles.h"
#include "model/pictures.h"
#include "model/spec.h"
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tridrake {

// the first tensor whose bytes are not all inside a GGUF file of this size; empty: the file is complete
std::string cut_off(const gguf_context* header, uint64_t size);

struct Layer {
    bool sparse;
    // hyper-connections, before the mixer [0] and before the experts [1]
    const float* hc_norm[2];
    Mat hc_down[2], hc_up[2];
    // experts, as in the file and (if shared with the NPU, or in a format that the CPU does not take by rows) as NPU tiles; one shared expert with its own weight
    Mat router, gate, up, down, shared_gate, shared_up, shared_down;
    Tiles gate_tiles, up_tiles, down_tiles;
    const float* shared_weight;
    Mat out; // of the mixer, whichever it is
    // DeltaNet
    Mat qkv_gate, beta_alpha;
    std::vector<float> conv;
    const float *delta_bias, *log_decay, *out_norm;
    // sparse attention, and its index of blocks
    Mat q, k, v, index_q, index_k;
    const float *q_norm, *k_norm, *index_q_norm, *index_k_norm;
};

struct Model {
    struct File {
        gguf_context* g;
        const uint8_t* base;
        std::string path;
        ggml_context* shapes; // every tensor with its type and shape, without data
        uint64_t size;
        std::shared_ptr<FilePieces> pieces;
    };

    std::vector<File> files;
    std::map<std::string, std::pair<int, int64_t>> where; // tensor name -> file, index

    // weights that were converted, in their new format
    struct Made {
        ggml_tensor* shape;
        std::vector<uint8_t> data;
    };

    std::map<std::string, Made> made;
    Layer L[N_LAYER];
    const float* headnorm;
    Mat headdown, headup, output, embd;
    ggml_to_float_t embd_f;
    Pictures pictures; // what stands in the texts besides words
    // n-gram layer: a table with 16 rows per token, read from the SSD, mixed into the streams before layer 1
    Mat ngram, pkey, pval;
    const float *pnk, *pnq, *pnc;
    std::vector<float> pconv;
    std::vector<std::string> vocab;
    double gb = 0; // read by warm()

    void open(const std::string& path); // one GGUF file
    // The whole model. If the name says that the file is one of several, the others are found next to it.
    void load(const std::string& file);
    // Whether the open files are the model that TriDrake runs, complete and in formats that it knows: an error text, or an empty one. Looks only at
    // their headers.
    std::string problem() const;
    Mat mat(const std::string& name, int inputs) const;
    const float* vec(const std::string& name) const;
    // type and shape of a tensor, and where its bytes are
    std::pair<const ggml_tensor*, const uint8_t*> tensor(const std::string& name) const;
    // Copies bytes of a tensor, `from` as tensor() gives it. For large amounts and scattered rows: it does not go through the mapping of the file.
    bool read(const uint8_t* from, size_t bytes, void* to) const;
    void ngram_read(const int64_t* rows, size_t count, uint8_t* to) const; // rows of the table, as in the file
    // They could not be read and are zeros. So everything that was computed since then is wrong. Whoever answers a request looks here after every pass,
    // uses nothing of it, sets this back and gives NO_ROWS as the reason.
    mutable std::atomic<bool> rows_missing{false};
    static constexpr const char* NO_ROWS = "the model file cannot be read from the SSD at the moment";

    // use the expert copy in NPU memory: its address for every expert tensor. A few tiles of each are compared with the file first.
    struct TilesAt {
        const void* p = nullptr;
        bool pairs = false; // math/tiles.h
    };

    // layers [from, to) only, for a reader that holds the other ones elsewhere (StreamReader). verify: pack a few tiles of each weight out of
    // the file and compare them with what `at` holds; false for tiles that came from the device, which the library has laid out itself
    bool share(const std::map<std::string, TilesAt>& at, int from = 0, int to = N_LAYER, bool verify = true);
    int share_layer(int layer, const std::map<std::string, TilesAt>& at, bool verify = true); // only one. Returns how many samples are wrong
    // Matrices of 4 bits outside the experts: some have a minimum. Then all become tiles with one, because the GPU's programs take one form.
    bool minimums = false;
    bool eight_bits = false; // some of those matrices have 8 bits
    ggml_type tiles_of(const ggml_tensor* t, bool expert) const;
    bool rows_will_do() const; // the CPU can compute with the experts as they are in the file
    void tile_here(int from = 0, int to = N_LAYER); // without NPU and GPU: build the same tiles in ordinary memory from the file
    // what the NPU and GPU need for the weights of these layers, the experts as tiles; with the last layer for the output head too.
    // experts = false: without what the CPU computes for the NPU, the experts and the output head
    double shared_gb(int from = 0, int to = N_LAYER, bool experts = true) const;
    std::string rounded() const;    // formats of experts that no tile holds exactly, for a message; usually none
    void warm();                    // bring every weight a token can touch into RAM, except the n-gram table
    std::string text(int id) const; // a token's bytes
    void embedding(int token,
                   float* out) const; // what a token, a word or a piece of a picture, enters the first layer with

private:
    void convert();
    static std::vector<float> flip4(const Mat& m, int channels);
};

} // namespace tridrake
