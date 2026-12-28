// Takes the model's tokens as they come and tells thinking, text and tool calls apart. A call comes in Qwen4's form,
//   <tool_call> <function=NAME> <parameter=KEY> VALUE </parameter> ... </function> </tool_call>
// and leaves as one JSON object with the types that the tool's schema asks for, in pieces: a long text argument does not wait for its end.
#pragma once
#include "serve/request.h"
#include <functional>

namespace tridrake {

class AnswerReader {
public:
    enum Mark { NONE, THINK_END, CALL_START, CALL_END }; // control tokens; the same letters typed as text are not

    // thinks: the answer starts with thinking. emit gets every finished piece.
    AnswerReader(const Request& r, bool thinks, std::function<void(const Event&)> emit);

    // the text of the next token; false = the answer ends here
    bool add(const std::string& piece, Mark mark);
    void finish(); // no more tokens: what was held back goes out

    const Answer& answer() const { return done; } // without a call that was cut off

    bool stopped() const { return found_stop; }

    const std::string& stop() const { return stop_text; }

private:
    enum State { THINKING, TEXT, CALL_NAME, PARAMETERS, VALUE, CALL_OVER };

    enum Type { STRING, OTHER, EITHER }; // what the schema allows for a parameter

    bool step(); // one step on what is held; false = more tokens are needed
    void say(Event::Kind kind, std::string& all, size_t keep);
    void not_a_call();
    void argument(const std::string& json);
    void open_parameter(const std::string& name);
    void close_parameter(std::string value);
    void close_call();

    const Request& r;
    std::function<void(const Event&)> emit;
    State state;
    std::string held; // not yet given away: it may be the start of something
    std::string gap;  // white space before a call, in case it turns out to be none
    Answer done;
    std::string stop_text;
    bool found_stop = false, enough = false;
    // the call being read
    ToolCall call;
    std::string json;
    Json schema;
    Type type = STRING;
    bool first_line = false, any = false;
};

std::string random_id(const std::string& prefix); // 24 letters and digits after the prefix

} // namespace tridrake
