// OpenAI's chat completions: POST /v1/chat/completions
#include "serve/answer.h"
#include "serve/api.h"
#include <cmath>
#include <ctime>

namespace tridrake::openai {
namespace {

// {"url": "data:...", "detail": "low"}, or only the URL
void picture(const Json& p, Message& r) {
    if (p.is_string()) return show(r, p);
    show(r, p.at("url"), has(p, "detail") ? p["detail"].get<std::string>() : "");
}

void content(const Json& m, Message& r) {
    if (!has(m, "content")) return;
    const Json& c = m["content"];
    if (c.is_string()) {
        r.text = c;
        return;
    }
    for (auto& part : c) {
        const std::string type = part.at("type");
        if (type == "text")
            r.text += part.at("text").get<std::string>();
        else if (type == "refusal")
            r.text += part.at("refusal").get<std::string>();
        else if (type == "image_url" && (r.role == Message::USER || r.role == Message::TOOL))
            show_if_possible(r, type, [&] { picture(part.at("image_url"), r); });
        else if (r.role == Message::TOOL)
            leave_out(r, type);
        else
            throw BadRequest("content of type \"" + type +
                             "\" is not supported: this server reads text, and pictures of the user and of tools");
    }
}

Message message(const Json& m) {
    Message r;
    const std::string role = m.at("role");
    if (role == "system" || role == "developer")
        r.role = Message::SYSTEM;
    else if (role == "user")
        r.role = Message::USER;
    else if (role == "tool") {
        r.role = Message::TOOL;
        if (has(m, "tool_call_id")) r.call_id = m["tool_call_id"];
    } else if (role == "assistant") {
        r.role = Message::ASSISTANT;
        for (const char* key : {"reasoning_content", "reasoning"})
            if (r.thinking.empty() && has(m, key) && m[key].is_string()) r.thinking = m[key];
        if (has(m, "tool_calls"))
            for (auto& c : m["tool_calls"]) {
                if (!has(c, "function")) throw BadRequest("only tool calls of type \"function\" are supported");
                const Json& f = c["function"];
                ToolCall call;
                if (has(c, "id")) call.id = c["id"];
                call.name = f.at("name");
                if (has(f, "arguments")) {
                    const Json& a = f["arguments"];
                    if (a.is_object())
                        call.arguments = a;
                    else if (const std::string s = a; !s.empty()) {
                        if (too_deep(s))
                            throw BadRequest("the arguments of tool call " + call.name + " are nested too deeply");
                        call.arguments = Json::parse(s, nullptr, false);
                    }
                    if (!call.arguments.is_object())
                        throw BadRequest("the arguments of tool call " + call.name + " are not a JSON object");
                }
                r.calls.push_back(std::move(call));
            }
    } else
        throw BadRequest("unknown role \"" + role + "\"");
    content(m, r);
    return r;
}

class ChatWriter : public Writer {
public:
    ChatWriter(const Request& r, std::string model) : r(r), model(std::move(model)) {}

    std::string start(int prompt_tokens) override {
        prompt = prompt_tokens;
        return delta({{"role", "assistant"}, {"content", ""}});
    }

    std::string add(const Event& e) override {
        switch (e.kind) {
        case Event::THINKING:
            return delta({{"reasoning_content", e.text}});
        case Event::TEXT:
            return delta({{"content", e.text}});
        case Event::CALL:
            ++calls;
            return call({{"index", calls - 1},
                         {"id", e.id},
                         {"type", "function"},
                         {"function", {{"name", e.text}, {"arguments", ""}}}});
        case Event::ARGUMENTS:
            return call({{"index", calls - 1}, {"function", {{"arguments", e.text}}}});
        case Event::READING: { // as llama.cpp's server does
            Json j = head("chat.completion.chunk");
            j["choices"] = Json::array();
            j["prompt_progress"] = {{"total", prompt}, {"cache", e.known}, {"processed", e.read}, {"time_ms", e.ms}};
            return line(j);
        }
        case Event::CALL_END:
            break;
        }
        return "";
    }

    std::string end(const Outcome& o) override {
        std::string s;
        Json last = chunk(Json::object(), reason(o));
        if (r.stream_usage) {
            s = line(last);
            last = head("chat.completion.chunk");
            last["choices"] = Json::array();
            last["usage"] = usage(o);
        }
        last["timings"] = timings(o);
        return s + line(last) + "data: [DONE]\n\n";
    }

    std::string alive() override { return ": working\n\n"; }

    std::string failed(const std::string& why) override { return line(error(500, why, BadRequest::OTHER)); }

    Json whole(const Answer& a, const Outcome& o) override {
        Json m = {{"role", "assistant"}, {"content", a.text}};
        if (!a.thinking.empty()) m["reasoning_content"] = a.thinking;
        if (!a.calls.empty()) {
            if (a.text.empty()) m["content"] = nullptr;
            for (auto& c : a.calls)
                m["tool_calls"].push_back({{"id", c.id},
                                           {"type", "function"},
                                           {"function", {{"name", c.name}, {"arguments", compact(c.arguments)}}}});
        }
        Json j = head("chat.completion");
        j["choices"] =
            Json::array({{{"index", 0}, {"message", m}, {"logprobs", nullptr}, {"finish_reason", reason(o)}}});
        j["usage"] = usage(o);
        j["timings"] = timings(o);
        return j;
    }

private:
    static std::string line(const Json& j) { return "data: " + compact(j) + "\n\n"; }

    static const char* reason(const Outcome& o) {
        return o.reason == Outcome::LENGTH ? "length" : o.reason == Outcome::CALLS ? "tool_calls" : "stop";
    }

    static Json usage(const Outcome& o) {
        return {{"prompt_tokens", o.prompt},
                {"completion_tokens", o.written},
                {"total_tokens", o.prompt + o.written},
                {"prompt_tokens_details", {{"cached_tokens", o.known}}},
                {"completion_tokens_details", {{"reasoning_tokens", o.thought}}}};
    }

    // not OpenAI's, but llama.cpp's server has it, and chat programs show it
    static Json timings(const Outcome& o) {
        auto rounded = [](double x) {
            return std::round(x * 100) / 100;
        };
        auto speed = [&](int n, double ms) {
            return ms > 0 ? rounded(n * 1e3 / ms) : 0.;
        };
        const int read = o.prompt - o.known;
        return {{"cache_n", o.known},
                {"prompt_n", read},
                {"prompt_ms", rounded(o.read_ms)},
                {"prompt_per_second", speed(read, o.read_ms)},
                {"predicted_n", o.written},
                {"predicted_ms", rounded(o.write_ms)},
                {"predicted_per_second", speed(o.written, o.write_ms)}};
    }

    Json head(const char* object) const {
        return {{"id", id}, {"object", object}, {"created", created}, {"model", model}};
    }

    std::string delta(const Json& d) const { return line(chunk(d)); }

    Json chunk(const Json& d, const char* finish = nullptr) const {
        Json j = head("chat.completion.chunk");
        j["choices"] = Json::array(
            {{{"index", 0}, {"delta", d}, {"logprobs", nullptr}, {"finish_reason", finish ? Json(finish) : Json()}}});
        return j;
    }

    std::string call(const Json& c) const { return delta({{"tool_calls", Json::array({c})}}); }

    const Request& r;
    std::string model, id = random_id("chatcmpl-");
    int64_t created = std::time(nullptr);
    int calls = 0, prompt = 0;
};

} // namespace

Chat::Effort effort(const std::string& s) {
    if (s == "none") return Chat::Effort::off;
    if (s == "minimal" || s == "low") return Chat::Effort::low;
    if (s == "medium" || s == "high") return Chat::Effort::high; // the model knows no step between low and high
    if (s == "xhigh" || s == "max") return Chat::Effort::xhigh;
    throw BadRequest("unknown reasoning_effort \"" + s + "\"; use none, low, medium, high or xhigh");
}

const char* name_of(Chat::Effort e) {
    return e == Chat::Effort::off    ? "none"
           : e == Chat::Effort::low  ? "low"
           : e == Chat::Effort::high ? "high"
                                     : "xhigh";
}

Request parse(const Json& b) {
    Request r;
    r.call_prefix = "call_";
    for (auto& m : b.at("messages")) r.messages.push_back(message(m));
    if (r.messages.empty()) throw BadRequest("messages is empty");
    if (has(b, "tools"))
        for (auto& t : b["tools"]) {
            if (!has(t, "function")) throw BadRequest("only tools of type \"function\" are supported");
            const Json& f = t["function"];
            r.tools.push_back({f.at("name"), t, has(f, "parameters") ? f["parameters"] : Json::object()});
        }
    if (has(b, "tool_choice")) {
        const Json& c = b["tool_choice"];
        if (c == "none")
            r.tools.clear();
        else if (c == "required")
            r.must_call = true;
        else if (c.is_object()) {
            r.must_call = true;
            r.must_name = c.at("function").at("name");
        } else if (c != "auto")
            throw BadRequest("unknown tool_choice");
    }
    if (has(b, "parallel_tool_calls")) r.one_call = !b["parallel_tool_calls"].get<bool>();
    if (has(b, "max_tokens")) r.most = limit(b["max_tokens"]);
    if (has(b, "max_completion_tokens")) r.most = limit(b["max_completion_tokens"]);
    if (has(b, "temperature")) r.temperature = b["temperature"].get<float>();
    if (has(b, "top_p")) r.top_p = b["top_p"].get<float>();
    if (has(b, "top_k")) r.top_k = limit(b["top_k"]); // not OpenAI's, but common
    if (has(b, "seed") && b["seed"].get<int64_t>() >= 0) r.seed = b["seed"].get<uint64_t>() + 1; // 0 is our "any"
    if (has(b, "stop")) {
        if (b["stop"].is_string())
            r.stop = {b["stop"].get<std::string>()};
        else
            r.stop = b["stop"].get<std::vector<std::string>>();
    }
    if (has(b, "stream")) r.stream = b["stream"];
    if (has(b, "return_progress")) r.progress = r.stream && b["return_progress"].get<bool>();
    if (has(b, "stream_options")) r.stream_usage = b["stream_options"].value("include_usage", false);
    if (has(b, "reasoning_effort")) r.effort = effort(b["reasoning_effort"]);
    if (has(b, "chat_template_kwargs") && !b["chat_template_kwargs"].value("enable_thinking", true))
        r.effort = Chat::Effort::off; // how vLLM and llama.cpp let clients switch it off
    // what would change the answer is refused, not ignored
    if (has(b, "n") && b["n"] != 1) throw BadRequest("n must be 1: this server gives one answer per request");
    if (has(b, "logprobs") && b["logprobs"] != false) throw BadRequest("logprobs are not supported");
    if (has(b, "response_format")) prescribe(r, b["response_format"]);
    if (has(b, "functions") && !b["functions"].empty())
        throw BadRequest("functions is the old form of tools and not supported: use tools");
    if (has(b, "web_search_options")) throw BadRequest("web_search_options: this server cannot search the web");
    if (has(b, "logit_bias") && !b["logit_bias"].empty()) throw BadRequest("logit_bias is not supported");
    if (has(b, "modalities"))
        for (auto& m : b["modalities"])
            if (m != "text") throw BadRequest("modalities: this server writes text only");
    return r;
}

std::unique_ptr<Writer> writer(const Request& r, const std::string& model) {
    return std::make_unique<ChatWriter>(r, model);
}

Json error(int status, const std::string& why, BadRequest::Kind kind) {
    return {{"error",
             {{"message", why},
              {"type", status >= 500 ? "server_error" : "invalid_request_error"},
              {"param", nullptr},
              {"code", kind == BadRequest::TOO_LONG ? Json("context_length_exceeded")
                       : status == 401              ? Json("invalid_api_key")
                                                    : Json()}}}};
}

} // namespace tridrake::openai
