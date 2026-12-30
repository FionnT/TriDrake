#include "run/tokenizer.h"
#include "base/windows.h"
#include "llama.h"
#include "npu/device.h"
#include <cstdio>
#include <delayimp.h>

namespace tridrake {

bool Tokenizer::open(const std::string& model_file) {
    npu_settings(); // the NPU library may be loaded along with llama.dll
    // llama.dll and ggml.dll are loaded on first use (/DELAYLOAD). On Arm64 the code that does that on the first call to a function of theirs
    // does not keep x8, the register in which a caller hands over the memory for a struct that is returned by value: the first call to
    // llama_model_default_params() would write through a null pointer. Loading them here, before any such call, avoids it. If a file is
    // missing, the hook in main() says so and ends the program.
    for (const char* dll : {"llama.dll", "ggml.dll"})
        if (FAILED(__HrLoadAllImportsForDll(dll))) return false;
    llama_log_set(
        [](ggml_log_level l, const char* s, void*) {
            if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
        },
        nullptr);
    auto p = llama_model_default_params();
    ggml_backend_dev_t none[1] = {nullptr};
    p.vocab_only = true;
    p.devices = none;
    m = llama_model_load_from_file(model_file.c_str(), p);
    v = m ? llama_model_get_vocab(m) : nullptr;
    return v;
}

Tokenizer::~Tokenizer() {
    if (m) llama_model_free(m);
}

std::vector<int> Tokenizer::encode(const std::string& text, bool marks) const {
    std::vector<int> ids(text.size() + 8);
    int n = llama_tokenize(v, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, marks);
    if (n < 0) { // more tokens than bytes: does not happen with this vocabulary, but costs nothing to handle
        ids.resize(size_t(-n));
        n = llama_tokenize(v, text.data(), (int) text.size(), ids.data(), (int) ids.size(), false, marks);
    }
    ids.resize(size_t(n < 0 ? 0 : n));
    return ids;
}

bool Tokenizer::ends_text(int id) const {
    return llama_vocab_is_eog(v, id);
}

void Chat::add(std::vector<int>& ids, const std::string& text, bool marks) const {
    const auto x = tok.encode(text, marks);
    ids.insert(ids.end(), x.begin(), x.end());
}

std::vector<int> Chat::user(const std::string& text, bool answered, const std::vector<Picture>& pictures) {
    static const char* const NAME[] = {"off", "low", "high", "xhigh"};
    std::vector<int> ids;
    if (first) {
        add(ids, std::string("<|im_start|>system\nReasoning effort is set to ") + NAME[(int) effort] + ".<|im_end|>\n",
            true);
        if (!system.empty()) {
            add(ids, "<|im_start|>", true);
            add(ids, "system\n" + system, false); // together: several line breaks may be one token
            add(ids, "<|im_end|>\n", true);
        }
    } else
        add(ids, answered ? "\n" : "<|im_end|>\n", true);
    first = false;
    add(ids, "<|im_start|>", true);
    std::string before = "user\n";
    for (const Picture& p : pictures) {
        add(ids, before, false);
        add(ids, "<|vision_start|>", true);
        for (int i = 0; i < p.pieces(); ++i) ids.push_back(p.first + i);
        add(ids, "<|vision_end|>", true);
        before.clear();
    }
    add(ids, before + text, false);
    add(ids,
        effort == Effort::off ? "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                              : "<|im_end|>\n<|im_start|>assistant\n<think>",
        true);
    return ids;
}

} // namespace tridrake
