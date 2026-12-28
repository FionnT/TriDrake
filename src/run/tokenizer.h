// Text to token ids, with llama.cpp's tokenizer (only the vocabulary is loaded), and the chat format of Qwen4
#pragma once
#include "model/pictures.h"
#include <string>
#include <vector>

struct llama_model;
struct llama_vocab;

namespace tridrake {

class Tokenizer {
public:
    Tokenizer() = default;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    ~Tokenizer();
    bool open(const std::string& model_file);

    // control marks such as <|im_start|> become control tokens only if `marks`; text from people or files must never do that
    std::vector<int> encode(const std::string& text, bool marks) const;
    bool ends_text(int id) const; // <|im_end|> and the like

    const llama_vocab* vocabulary() const { return v; }

private:
    llama_model* m = nullptr;
    const llama_vocab* v = nullptr;
};

// The model's chat template for messages of the user. Every call returns only what comes after the text so far, so a conversation is only ever
// extended: nothing has to be read twice. The model's thinking stays in the conversation, as in its own template.
class Chat {
public:
    enum class Effort { off, low, high, xhigh };

    Chat(const Tokenizer& tokenizer, Effort effort, std::string system_message = "")
        : tok(tokenizer), effort(effort), system(std::move(system_message)) {}

    // a message from the user and the opening of the answer. The answer itself must end with <|im_end|>; `answered` says whether it did.
    // Pictures come before the text.
    std::vector<int> user(const std::string& text, bool answered = true, const std::vector<Picture>& pictures = {});

    void restart() { first = true; }

    void resume() { first = false; } // the engine has got a conversation from elsewhere

private:
    void add(std::vector<int>& ids, const std::string& text, bool marks) const;

    const Tokenizer& tok;
    Effort effort;
    std::string system;
    bool first = true;
};

} // namespace tridrake
