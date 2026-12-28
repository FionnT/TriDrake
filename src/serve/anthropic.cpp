// Anthropic's messages: POST /v1/messages
#include "serve/answer.h"
#include "serve/api.h"

namespace tridrake::anthropic {
namespace {

void join(std::string& all, const std::string& s) {
    if (!all.empty() && !s.empty()) all += "\n";
    all += s;
}

// the system message: a text or a list of texts
std::string system_text(const Json& s) {
    if (s.is_string()) return s;
    std::string all;
    for (auto& part : s) {
        const std::string t = part.at("text");
        // Claude Code's first line for Anthropic's accounting changes with every request. In the prompt it would mean reading it all again.
        if (t.rfind("x-anthropic-billing-header:", 0) != 0) join(all, t);
    }
    return all;
}

// the next text of a message; one that follows a picture directly needs no line break
void add_text(Message& m, const std::string& s) {
    if (!m.pictures.empty() && m.pictures.back().at == m.text.size())
        m.text += s;
    else
        join(m.text, s);
}

void picture(const Json& block, Message& m) {
    const Json& s = block.at("source");
    const std::string type = s.at("type");
    if (type == "base64") return show_base64(m, s.at("data"));
    if (type == "url") return show(m, s.at("url"));
    throw BadRequest("a picture with a source of type \"" + type +
                     "\": this server keeps no files, send the picture itself");
}

void tool_result(const Json& block, Message& m) {
    if (!has(block, "content")) return;
    const Json& c = block["content"];
    if (c.is_string()) {
        m.text = c;
        return;
    }
    for (auto& part : c) {
        const std::string type = part.at("type");
        if (type == "text")
            add_text(m, part.at("text"));
        else if (type == "image")
            show_if_possible(m, type, [&] { picture(part, m); });
        else
            leave_out(m, type);
    }
}

// one message becomes several: the model expects every tool result in a message of its own
void messages(const Json& m, std::vector<Message>& all) {
    const std::string role = m.at("role");
    if (role != "user" && role != "assistant" && role != "system") throw BadRequest("unknown role \"" + role + "\"");
    Message r;
    r.role = role == "user" ? Message::USER : role == "assistant" ? Message::ASSISTANT : Message::SYSTEM;
    const Json& c = m.at("content");
    if (c.is_string())
        r.text = c;
    else if (role == "system")
        r.text = system_text(c);
    else
        for (auto& block : c) {
            const std::string type = block.at("type");
            if (type == "text") {
                if (r.role == Message::ASSISTANT)
                    r.text += block.at("text").get<std::string>();
                else
                    add_text(r, block.at("text"));
            } else if (type == "image" && r.role == Message::USER) {
                picture(block, r);
            } else if (type == "tool_result" && r.role == Message::USER) {
                Message result;
                result.role = Message::TOOL;
                tool_result(block, result);
                result.call_id = block.at("tool_use_id");
                all.push_back(std::move(result));
            } else if (type == "tool_use" && r.role == Message::ASSISTANT) {
                ToolCall call{block.at("id"), block.at("name"), block.at("input")};
                if (!call.arguments.is_object()) throw BadRequest("tool_use.input must be an object");
                r.calls.push_back(std::move(call));
            } else if (type == "thinking" && r.role == Message::ASSISTANT)
                r.thinking += block.at("thinking").get<std::string>();
            else if (type != "redacted_thinking")
                throw BadRequest("content of type \"" + type +
                                 "\" is not supported: this server reads text and pictures");
        }
    if (r.role == Message::USER && r.text.empty() && r.pictures.empty() && !all.empty() &&
        all.back().role == Message::TOOL)
        return;
    all.push_back(std::move(r));
}

Chat::Effort effort(const std::string& s) {
    if (s == "low") return Chat::Effort::low;
    if (s == "medium" || s == "high") return Chat::Effort::high; // the model knows no step between low and high
    if (s == "xhigh" || s == "max") return Chat::Effort::xhigh;
    throw BadRequest("unknown output_config.effort \"" + s + "\"");
}

class MessageWriter : public Writer {
public:
    MessageWriter(const Request& r, std::string model) : r(r), model(std::move(model)) {}

    std::string start(int prompt_tokens) override {
        Json m = head();
        m["content"] = Json::array();
        m["stop_reason"] = m["stop_sequence"] = nullptr;
        m["usage"] = {{"input_tokens", prompt_tokens},
                      {"cache_creation_input_tokens", 0},
                      {"cache_read_input_tokens", 0},
                      {"output_tokens", 0}};
        return event({{"type", "message_start"}, {"message", m}});
    }

    std::string add(const Event& e) override {
        std::string s;
        switch (e.kind) {
        case Event::THINKING:
            s = open(e.kind, {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}});
            return r.hide_thinking ? s : s + delta({{"type", "thinking_delta"}, {"thinking", e.text}});
        case Event::TEXT:
            s = open(e.kind, {{"type", "text"}, {"text", ""}});
            return s + delta({{"type", "text_delta"}, {"text", e.text}});
        case Event::CALL:
            s = close();
            return s + open(e.kind, {{"type", "tool_use"}, {"id", e.id}, {"name", e.text}, {"input", Json::object()}});
        case Event::ARGUMENTS:
            return delta({{"type", "input_json_delta"}, {"partial_json", e.text}});
        case Event::READING:
            break;
        case Event::CALL_END:
            return close();
        }
        return s;
    }

    std::string end(const Outcome& o) override {
        return close() +
               event({{"type", "message_delta"},
                      {"delta", {{"stop_reason", reason(o)}, {"stop_sequence", stop(o)}}},
                      {"usage", usage(o)}}) +
               event({{"type", "message_stop"}});
    }

    std::string alive() override { return event({{"type", "ping"}}); }

    std::string failed(const std::string& why) override {
        return event({{"type", "error"}, {"error", {{"type", "api_error"}, {"message", why}}}});
    }

    Json whole(const Answer& a, const Outcome& o) override {
        Json m = head();
        m["content"] = Json::array();
        if (!a.thinking.empty())
            m["content"].push_back(
                {{"type", "thinking"}, {"thinking", r.hide_thinking ? "" : a.thinking}, {"signature", SIGNATURE}});
        if (!a.text.empty()) m["content"].push_back({{"type", "text"}, {"text", a.text}});
        for (auto& c : a.calls)
            m["content"].push_back({{"type", "tool_use"}, {"id", c.id}, {"name", c.name}, {"input", c.arguments}});
        m["stop_reason"] = reason(o);
        m["stop_sequence"] = stop(o);
        m["usage"] = usage(o);
        return m;
    }

private:
    // clients send it back with the thinking. Here it proves nothing and is not checked.
    static constexpr const char* SIGNATURE = "tridrake";

    static std::string event(const Json& j) {
        return "event: " + j["type"].get<std::string>() + "\ndata: " + compact(j) + "\n\n";
    }

    Json head() const { return {{"id", id}, {"type", "message"}, {"role", "assistant"}, {"model", model}}; }

    std::string delta(const Json& d) const {
        return event({{"type", "content_block_delta"}, {"index", index}, {"delta", d}});
    }

    std::string open(int kind, const Json& block) {
        if (kind == current) return "";
        const std::string s = close();
        current = kind;
        ++index;
        return s + event({{"type", "content_block_start"}, {"index", index}, {"content_block", block}});
    }

    std::string close() {
        if (current < 0) return "";
        std::string s;
        if (current == Event::THINKING) s = delta({{"type", "signature_delta"}, {"signature", SIGNATURE}});
        current = -1;
        return s + event({{"type", "content_block_stop"}, {"index", index}});
    }

    static const char* reason(const Outcome& o) {
        switch (o.reason) {
        case Outcome::LENGTH:
            return "max_tokens";
        case Outcome::STOP_TEXT:
            return "stop_sequence";
        case Outcome::CALLS:
            return "tool_use";
        default:
            return "end_turn";
        }
    }

    static Json stop(const Outcome& o) { return o.reason == Outcome::STOP_TEXT ? Json(o.stop) : Json(); }

    static Json usage(const Outcome& o) {
        return {{"input_tokens", o.prompt - o.known},
                {"cache_creation_input_tokens", 0},
                {"cache_read_input_tokens", o.known},
                {"output_tokens", o.written}};
    }

    const Request& r;
    std::string model, id = random_id("msg_");
    int index = -1, current = -1;
};

} // namespace

Request parse(const Json& b) {
    Request r;
    r.call_prefix = "toolu_";
    // With a thread, later requests bring only the new messages. The packages of Anthropic use one for their tool runner if they can.
    if (has(b, "thread"))
        throw BadRequest("thread is not supported: this server keeps no conversations, send all messages every time",
                         BadRequest::NO_THREADS);
    if (has(b, "compaction")) throw BadRequest("compaction is not supported");
    if (has(b, "mcp_servers") && !b["mcp_servers"].empty())
        throw BadRequest("mcp_servers is not supported: this server connects to no others");
    if (has(b, "system")) {
        Message m;
        m.role = Message::SYSTEM;
        m.text = system_text(b["system"]);
        if (!m.text.empty()) r.messages.push_back(std::move(m));
    }
    const Json& all = b.at("messages");
    if (!all.is_array() || all.empty()) throw BadRequest("messages is empty");
    for (auto& m : all) messages(m, r.messages);
    if (r.messages.back().role == Message::ASSISTANT)
        throw BadRequest("the conversation must end with a user message: the start of an answer cannot be given");
    if (has(b, "tools"))
        for (auto& t : b["tools"]) {
            const std::string name = t.at("name");
            // Claude Code asks this way for each of its searches and shows the model what the server says: the model should not try again and again
            if (!has(t, "input_schema") && t.value("type", "").rfind("web_search", 0) == 0)
                throw BadRequest("this server cannot search the web, and trying again does not change that. Do not look for "
                                 "another way: answer without a search, and say that web search is not available");
            if (!has(t, "input_schema"))
                throw BadRequest("tool \"" + name +
                                 "\" has no input_schema: tools that Anthropic runs or defines do not exist here");
            Json f = {{"name", name}};
            if (has(t, "description")) f["description"] = t["description"];
            f["parameters"] = t["input_schema"];
            r.tools.push_back({name, {{"type", "function"}, {"function", f}}, t["input_schema"]});
        }
    if (has(b, "tool_choice")) {
        const Json& c = b["tool_choice"];
        const std::string type = c.at("type");
        if (type == "none")
            r.tools.clear();
        else if (type == "any")
            r.must_call = true;
        else if (type == "tool") {
            r.must_call = true;
            r.must_name = c.at("name");
        } else if (type != "auto")
            throw BadRequest("unknown tool_choice \"" + type + "\"");
        r.one_call = c.value("disable_parallel_tool_use", false);
    }
    if (has(b, "max_tokens")) r.most = limit(b["max_tokens"]);
    if (has(b, "temperature")) r.temperature = b["temperature"].get<float>();
    if (has(b, "top_p")) r.top_p = b["top_p"].get<float>();
    if (has(b, "top_k")) r.top_k = limit(b["top_k"]);
    if (has(b, "stop_sequences")) r.stop = b["stop_sequences"].get<std::vector<std::string>>();
    if (has(b, "stream")) r.stream = b["stream"];
    if (has(b, "output_config")) {
        const Json& c = b["output_config"];
        if (has(c, "effort")) r.effort = effort(c["effort"]);
        if (has(c, "format")) prescribe(r, c["format"]);
    }
    if (has(b, "thinking")) {
        const Json& t = b["thinking"];
        const std::string type = t.at("type");
        if (type == "disabled" || type == "between_tools") // the second is how some models of Anthropic name it
            r.effort = Chat::Effort::off;
        else if (type != "enabled" && type != "adaptive")
            throw BadRequest("unknown thinking.type \"" + type + "\"");
        r.hide_thinking = t.value("display", "") == "omitted";
    }
    return r;
}

std::unique_ptr<Writer> writer(const Request& r, const std::string& model) {
    return std::make_unique<MessageWriter>(r, model);
}

Json error(int status, const std::string& why, BadRequest::Kind kind, const std::string& request_id) {
    const char* type = status == 401   ? "authentication_error"
                       : status == 403 ? "permission_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 529 ? "overloaded_error"
                       : status >= 500 ? "api_error"
                                       : "invalid_request_error";
    Json e = {{"type", type}, {"message", why}};
    if (kind == BadRequest::NO_THREADS) e["details"] = {{"error_code", "thread_unsupported_request"}};
    return {{"type", "error"}, {"error", e}, {"request_id", request_id}};
}

} // namespace tridrake::anthropic
