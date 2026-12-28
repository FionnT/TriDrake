// tok <model.gguf> <out folder> <file[@cut]=name> ...: text to token ids, loading only the vocabulary
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int c, char** v) {
    if (c < 4) return 1;
    llama_log_set(
        [](ggml_log_level l, const char* s, void*) {
            if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr);
        },
        nullptr);
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    ggml_backend_dev_t none[1] = {nullptr};
    mp.devices = none;
    llama_model* m = llama_model_load_from_file(v[1], mp);
    if (!m) {
        puts("no model");
        return 2;
    }
    const llama_vocab* voc = llama_model_get_vocab(m);
    for (int i = 3; i < c; ++i) {
        std::string f = v[i];
        const auto eq = f.rfind('=');
        const std::string name = f.substr(eq + 1);
        f = f.substr(0, eq);
        int cut = 0;
        const auto at = f.rfind('@');
        if (at != std::string::npos) {
            cut = atoi(f.c_str() + at + 1);
            f = f.substr(0, at);
        }
        std::ifstream in(f, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        if (s.empty()) {
            printf("empty: %s\n", f.c_str());
            return 3;
        }
        std::vector<llama_token> t(s.size() + 16);
        int n = llama_tokenize(voc, s.data(), (int) s.size(), t.data(), (int) t.size(), true, true);
        if (cut && cut < n) n = cut;
        std::ofstream(std::string(v[2]) + "/" + name + ".ids", std::ios::binary)
            .write((const char*) t.data(), size_t(n) * 4);
        printf("%s: %d tokens from %zu characters\n", name.c_str(), n, s.size());
    }
    return 0;
}
