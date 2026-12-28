// Turns a conversation, as a client sends it, into the tokens the model reads. The format is that of the chat template in the model file.
//
// Clients send the whole conversation every time, with the model's answers as text. Tokens made from that text need not be those the model
// wrote, and most clients leave out the thinking. Then the engine would have to read everything again. So the Transcript remembers the tokens
// of every answer and puts them back in where the client sends that answer again.
#pragma once
#include "serve/request.h"
#include <deque>
#include <functional>
#include <mutex>

namespace tridrake {

class Transcript {
public:
    // text to tokens; control marks such as <|im_start|> count only if `marks`
    using Encode = std::function<std::vector<int>(const std::string& text, bool marks)>;

    // finds a picture's pieces. Throws BadRequest if it cannot be shown
    using Look = std::function<void(Shown& picture)>;

    explicit Transcript(Encode encode, Look look = {}) : encode(std::move(encode)), look(std::move(look)) {}

    // up to the opening of the answer. May be called from several threads.
    // instructions, if wanted: how many of the tokens come before the first message
    std::vector<int> prompt(const Request& r, int* instructions = nullptr);
    // Do this before: it unpacks the pictures of r. Their pixels stay with r until the prompt has been read. Throws BadRequest
    // seen: is told about every picture before the next one is unpacked, and may throw too
    void look_at_pictures(Request& r, const std::function<void(const Shown&)>& seen = {}) const;
    // ids: all tokens the engine has read after this prompt, thinking included
    void remember(const std::vector<int>& prompt, const Answer& a, const std::vector<int>& ids);

    static constexpr size_t MOST = 4096; // answers kept

private:
    struct Written {
        uint64_t before; // hash of all tokens before the answer
        Answer answer;
        std::vector<int> ids;
    };

    const Written* find(uint64_t before, const Message& m) const;

    Encode encode;
    Look look;
    std::mutex lock;
    std::deque<Written> written; // the newest at the end
};

} // namespace tridrake
