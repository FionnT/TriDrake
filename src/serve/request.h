// A request for an answer, whichever API it came through, and the answer
#pragma once
#include "picture/eyes.h"
#include "run/sampler.h"
#include "run/tokenizer.h"
#include "serve/json.h"
#include <climits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tridrake {

struct ToolCall {
    std::string id, name;
    Json arguments = Json::object();
};

// a picture in a message
struct Shown {
    size_t at;                               // it stands before this byte of the text
    std::shared_ptr<const std::string> file; // as the client sent it: PNG, JPEG and so on
    int most = INT_MAX;                      // pieces that the client wants at most
    Eyes::Seen seen = {};
};

struct Message {
    enum Role { SYSTEM, USER, ASSISTANT, TOOL } role = USER;

    std::string text;
    std::string thinking;        // of an assistant, if the client sent it back
    std::vector<ToolCall> calls; // of an assistant
    std::string call_id;         // of a tool's result: which call it answers
    std::vector<Shown> pictures; // of a user or a tool, in the order of the text
};

struct Tool {
    std::string name;
    Json shown;      // what the model gets to read: {"type": "function", "function": {...}}
    Json parameters; // JSON schema
    // OpenAI's responses: the name is made of the names of a group and of the tool; the input is plain text, not JSON
    std::string group = {}, own_name = {};
    bool plain = false;
};

struct Request {
    std::vector<Message> messages;
    std::vector<Tool> tools;
    std::string call_prefix; // how the ids of tool calls start in this API

    bool must_call = false; // the answer has to be a tool call,
    std::string must_name;  // of this tool if not empty
    bool one_call = false;  // at most one tool call per answer

    std::optional<Chat::Effort> effort; // what is not set comes from the server's command line
    std::optional<float> temperature, top_p;
    std::optional<int> top_k;
    std::optional<uint64_t> seed;

    // a prescribed form of the answer: a JSON schema, and the rules made of it
    std::optional<Json> schema;
    std::string grammar;

    int most = INT_MAX; // tokens
    std::vector<std::string> stop;
    bool stream = false;
    bool stream_usage = false;  // OpenAI: a last piece with the token counts
    bool progress = false;      // llama.cpp's addition to OpenAI's API: tell how far the prompt has been read
    bool hide_thinking = false; // Anthropic: thinking blocks without text
    bool summary = false;       // OpenAI's responses: thinking is sent as its summary
};

// Adds a picture to the end of a message. url: "data:image/png;base64,...". detail: "low", or anything else. Throws BadRequest
void show(Message& m, const std::string& url, const std::string& detail = "");
void show_base64(Message& m, const std::string& data);
// A tool's result is sent again with every message. Refusing it would end the conversation for good, so what cannot be shown becomes a remark.
void leave_out(Message& m, const std::string& what, const std::string& why = "this model reads text and pictures only");
// add: adds a picture to m. What it refuses stays refused in a user's message, and is left out of a tool's result
void show_if_possible(Message& m, const std::string& what, const std::function<void()>& add);

// f: {"type": "text"}, {"type": "json_object"} or {"type": "json_schema", ..., "schema": {...}}. Throws BadRequest
void prescribe(Request& r, const Json& f);

// a finished answer
struct Answer {
    std::string thinking, text;
    std::vector<ToolCall> calls;
};

struct Outcome {
    enum Reason { END, LENGTH, STOP_TEXT, CALLS } reason = END;

    std::string stop; // the stop text that was found
    int prompt = 0;   // tokens of the request
    int known = 0;    // of those, how many did not have to be read again
    int written = 0;  // tokens of the answer
    int thought = 0;  // of those, thinking
    // for the tokens that were not known, without looking at pictures; and for the answer
    double read_ms = 0, write_ms = 0;
};

// a piece of an answer that is being written
struct Event {
    enum Kind { THINKING, TEXT, CALL, ARGUMENTS, CALL_END, READING } kind; // READING only if the request asks for it

    std::string text;    // ARGUMENTS: all pieces of a call together are one JSON object. CALL: the tool's name
    std::string id = {}; // CALL
    // READING: tokens of the prompt that are read by now, how many of them had been known before, and the time since the start
    int read = 0, known = 0, ms = 0;
};

// the client's mistake; what() is told to the client
struct BadRequest : std::runtime_error {
    // what programs react to by themselves
    enum Kind {
        OTHER,
        TOO_LONG,  // the conversation does not fit into the context: they shorten it
        NO_THREADS // the server is to keep the conversation: they send all of it instead
    } kind;

    explicit BadRequest(const std::string& what, Kind kind = OTHER) : std::runtime_error(what), kind(kind) {}
};

} // namespace tridrake
