// Reads with llama.cpp's own graph and memory. Needs a llama.dll with our three additions (third_party/patches), which hand out its tensors.
#pragma once
#include "llama.h"
#include "npu/device.h"
#include "accel/reader.h"
#include <map>

namespace tridrake {

class LlamaReader : public Reader {
public:
    LlamaReader() : Reader("NPU") {}

    ~LlamaReader() override { close(); }

    Cost cost() const override { return {380, 1.4}; }

    bool open(const char* path, int ctx, Model& M) override;
    void close() override;
    bool give(Engine& e, Drafter* d) override;
    void clear() override;
    bool own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) override;

    // llama.cpp's working memory grows with context x batch, so long contexts are read in smaller batches
    static int batch_for(int ctx) { return ctx <= 65536 ? 2048 : ctx <= 131072 ? 1024 : 512; }

    // bytes: buffers of a context; the drafter's features come on top
    static bool fits(size_t bytes, int batch) {
        return bytes + size_t(5) * batch * N_EMBD * sizeof(float) <= NPU_WINDOW;
    }

private:
    bool step(const std::vector<int>& all, int pos, int n, int features) override;
    void tap(bool on);
    void bring_up(int ctx);
    llama_context_params params(int ctx, int batch) const;
    int check_tiles(Model& M);
    const char* find_cache(); // locates llama.cpp's cache tensors; returns an error text, or nullptr

    llama_model* m = nullptr;
    llama_context* c = nullptr;
    bool taps = false;                           // layer features are being kept
    std::map<std::string, ggml_tensor*> experts; // by name
    std::vector<uint8_t> state;                  // the recurrent state on its way to the engine

    // llama.cpp's cache: rows of tokens in RAM that the NPU has mapped. The engine reads and writes them in place.
    struct Cache {
        uint8_t *k[N_SPARSE] = {}, *v[N_SPARSE] = {}; // laid out as KvCache wants it
        const uint8_t* index[N_SPARSE] = {};          // per token 128 values raw key, 128 values pooled key
        int rows = 0;
    } cache;

    bool (*in_order)(llama_context*, int) = nullptr; // is token i in row i, for the first n?
};

} // namespace tridrake
