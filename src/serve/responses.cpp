// OpenAI's responses: POST /v1/responses. The conversation is a list of items here: messages, thinking, calls and their results.
#include "serve/answer.h"
#include "serve/api.h"
#include <algorithm>
#include <ctime>
#include <utility>

namespace tridrake::responses {
namespace {

// A text, or a list of texts and pictures, to the end of a message. What cannot be shown is refused in a user's message, and elsewhere left out
// with a remark.
void content(const Json& c, Message& m) {
    if (c.is_string()) {
        m.text += c.get<std::string>();
        return;
    }
    const bool refuse = m.role == Message::USER || m.role == Message::SYSTEM;
    for (auto& part : c) {
        const std::string type = part.at("type");
        if (type == "input_text" || type == "output_text" || type == "text" || type == "summary_text" ||
            type == "reasoning_text")
            m.text += part.at("text").get<std::string>();
        else if (type == "refusal")
            m.text += part.at("refusal").get<std::string>();
        else if (type == "input_image" && (m.role == Message::USER || m.role == Message::TOOL))
            show_if_possible(m, type, [&] {
                if (!has(part, "image_url")) throw BadRequest("this server keeps no files: send the picture itself");
                show(m, part["image_url"], has(part, "detail") ? part["detail"].get<std::string>() : "");
            });
        else if (refuse)
            throw BadRequest("content of type \"" + type +
                             "\" is not supported: this server reads text, and pictures of the user and of tools");
        else
            leave_out(m, type);
    }
}

std::string text_of(const Json& c) {
    Message m;
    m.role = Message::ASSISTANT;
    content(c, m);
    return m.text;
}

std::string full_name(const Json& item) {
    const std::string name = item.at("name");
    return has(item, "namespace") ? item["namespace"].get<std::string>() + "__" + name : name;
}

// Items in the order in which they came. What the model said in one turn is several items; for the chat template it is one message.
class Conversation {
public:
    explicit Conversation(std::vector<Message>& all) : all(all) {}

    void add(const Json& item) {
        const std::string type = item.value("type", "message");
        if (type == "message") {
            const std::string role = item.at("role");
            if (role == "assistant") {
                if (!turn().text.empty() || !turn().calls.empty()) open = false; // one more answer
                turn().text = has(item, "content") ? text_of(item["content"]) : "";
                return;
            }
            Message& m = next(role == "user" ? Message::USER : Message::SYSTEM);
            if (role != "user" && role != "system" && role != "developer")
                throw BadRequest("unknown role \"" + role + "\"");
            if (has(item, "content")) content(item["content"], m);
        } else if (type == "reasoning") {
            std::string s = has(item, "content") ? text_of(item["content"]) : "";
            if (s.empty() && has(item, "summary")) s = text_of(item["summary"]);
            if (!turn().text.empty() || !turn().calls.empty()) open = false;
            turn().thinking += s;
        } else if (type == "function_call" || type == "custom_tool_call") {
            ToolCall c;
            if (has(item, "call_id")) c.id = item["call_id"];
            c.name = full_name(item);
            if (type == "custom_tool_call")
                c.arguments = {{"input", item.at("input")}};
            else if (const std::string s = item.value("arguments", ""); !s.empty()) {
                if (too_deep(s)) throw BadRequest("the arguments of tool call " + c.name + " are nested too deeply");
                c.arguments = Json::parse(s, nullptr, false);
            }
            if (!c.arguments.is_object())
                throw BadRequest("the arguments of tool call " + c.name + " are not a JSON object");
            turn().calls.push_back(std::move(c));
        } else if (type == "function_call_output" || type == "custom_tool_call_output") {
            Message& m = next(Message::TOOL);
            if (has(item, "call_id")) m.call_id = item["call_id"];
            // refusing it would end the conversation for good: the client sends the result again with every message
            if (has(item, "output")) content(item["output"], m);
        } else if (type == "item_reference")
            throw BadRequest("item_reference: this server keeps no answers. Send the whole conversation");
        else if (type == "compaction" || type == "compaction_summary")
            throw BadRequest("a conversation that OpenAI has shortened cannot be read here");
        // others, such as searches of the web, are no words of the conversation
    }

private:
    Message& next(Message::Role role) {
        open = false;
        all.emplace_back();
        all.back().role = role;
        return all.back();
    }

    // what the model says in this turn
    Message& turn() {
        if (!open) next(Message::ASSISTANT);
        open = true;
        return all.back();
    }

    std::vector<Message>& all;
    bool open = false; // the last message can still grow
};

void add_tool(const Json& t, const Json* group, std::vector<Tool>& all) {
    const std::string type = t.at("type");
    if (type == "namespace") {
        for (auto& x : t.at("tools")) add_tool(x, &t, all);
        return;
    }
    // OpenAI would do these by itself. Codex always offers a search. Without them the model works as if they did not exist.
    for (const char* theirs : {"web_search", "file_search", "image_generation", "code_interpreter", "tool_search"})
        if (type.rfind(theirs, 0) == 0) return;
    if (type != "function" && type != "custom")
        throw BadRequest("tools of type \"" + type + "\" are not supported, only \"function\" and \"custom\"");
    Tool x;
    x.own_name = t.at("name");
    if (group) x.group = group->at("name");
    x.name = x.group.empty() ? x.own_name : x.group + "__" + x.own_name;
    x.plain = type == "custom";
    std::string about = has(t, "description") ? t["description"].get<std::string>() : "";
    if (x.plain) {
        if (has(t, "format") && has(t["format"], "definition"))
            about += "\n\nThe input follows this grammar (" + t["format"].value("syntax", "") + "):\n" +
                     t["format"]["definition"].get<std::string>();
        x.parameters = {{"type", "object"},
                        {"properties", {{"input", {{"type", "string"}, {"description", "the whole input, as text"}}}}},
                        {"required", Json::array({"input"})}};
    } else
        x.parameters = has(t, "parameters") ? t["parameters"] : Json::object();
    Json f = {{"name", x.name}};
    if (!about.empty()) f["description"] = about;
    f["parameters"] = x.parameters;
    x.shown = {{"type", "function"}, {"function", f}};
    all.push_back(std::move(x));
}

class ItemWriter : public Writer {
public:
    ItemWriter(const Request& r, std::string model) : r(r), model(std::move(model)) {}

    std::string start(int) override {
        event("response.created", {{"response", response("in_progress")}});
        event("response.in_progress", {{"response", response("in_progress")}});
        return taken();
    }

    std::string add(const Event& e) override {
        const Kind wanted = e.kind == Event::THINKING ? THINKING : e.kind == Event::TEXT ? TEXT : CALL;
        if (e.kind == Event::CALL || (wanted != CALL && kind != wanted)) {
            close("completed");
            open(wanted, e);
            if (e.kind == Event::CALL) return taken();
        }
        if (e.kind == Event::CALL_END) {
            close("completed");
            return taken();
        }
        so_far += e.text;
        Json d = {{"item_id", id}, {"output_index", index()}, {"delta", e.text}};
        if (kind == THINKING) {
            d[r.summary ? "summary_index" : "content_index"] = 0;
            event(r.summary ? "response.reasoning_summary_text.delta" : "response.reasoning_text.delta", d);
        } else if (kind == TEXT) {
            d["content_index"] = 0;
            d["logprobs"] = Json::array();
            event("response.output_text.delta", d);
        } else if (!tool || !tool->plain) // the JSON around a plain input is ours: that goes out as a whole at the end
            event("response.function_call_arguments.delta", d);
        return taken();
    }

    std::string end(const Outcome& o) override {
        const char* const status = o.reason == Outcome::LENGTH ? "incomplete" : "completed";
        close(status);
        event(std::string("response.") + status, {{"response", response(status, &o)}});
        return taken();
    }

    // an event, not a comment: Codex gives up after five minutes without one
    std::string alive() override {
        event("response.in_progress", {{"response", response("in_progress")}});
        return taken();
    }

    std::string failed(const std::string& why) override {
        Json x = response("failed");
        x["error"] = {{"code", "server_error"}, {"message", why}};
        event("response.failed", {{"response", x}});
        return taken();
    }

    Json whole(const Answer& a, const Outcome& o) override {
        const char* const status = o.reason == Outcome::LENGTH ? "incomplete" : "completed";
        auto put = [&](Kind k, const Event& e, const std::string& all) {
            open(k, e);
            so_far = all;
            close(status);
        };
        if (!a.thinking.empty()) put(THINKING, {Event::THINKING, ""}, a.thinking);
        if (!a.text.empty()) put(TEXT, {Event::TEXT, ""}, a.text);
        for (auto& c : a.calls) put(CALL, {Event::CALL, c.name, c.id}, compact(c.arguments));
        return response(status, &o);
    }

private:
    enum Kind { NOTHING, THINKING, TEXT, CALL };

    // Events are added one by one: they are numbered, and the order in which C++ computes the parts of a sum is open.
    void event(const std::string& type, const Json& more) {
        Json j = {{"type", type}, {"sequence_number", number++}};
        j.update(more);
        out += "event: " + type + "\ndata: " + compact(j) + "\n\n";
    }

    std::string taken() { return std::exchange(out, {}); }

    int index() const { return (int) output.size(); } // of the item that is being written

    // the item that is being written, with what it has so far
    Json item(const char* status) const {
        if (kind == THINKING) {
            // Json::array, because a list with one element in braces is taken for that element
            const Json none = Json::array(),
                       words =
                           Json::array({{{"type", r.summary ? "summary_text" : "reasoning_text"}, {"text", so_far}}});
            const Json& all = so_far.empty() ? none : words;
            Json j = {{"id", id}, {"type", "reasoning"}, {"summary", r.summary ? all : none}};
            if (!r.summary) j["content"] = all;
            j["status"] = status;
            return j;
        }
        if (kind == TEXT) {
            const Json all = so_far.empty() ? Json::array() : Json::array({part()});
            return {{"id", id}, {"type", "message"}, {"status", status}, {"role", "assistant"}, {"content", all}};
        }
        const bool plain = tool && tool->plain;
        Json j = {{"id", id}, {"type", plain ? "custom_tool_call" : "function_call"}, {"status", status}};
        j["call_id"] = call_id;
        j["name"] = tool && !tool->own_name.empty() ? tool->own_name : name;
        if (tool && !tool->group.empty()) j["namespace"] = tool->group;
        j[plain ? "input" : "arguments"] = plain ? input() : so_far;
        return j;
    }

    Json part() const {
        return {{"type", "output_text"}, {"text", so_far}, {"annotations", Json::array()}, {"logprobs", Json::array()}};
    }

    std::string input() const {
        const Json j = Json::parse(so_far, nullptr, false);
        if (!j.is_object() || !has(j, "input")) return "";
        return j["input"].is_string() ? j["input"].get<std::string>() : compact(j["input"]);
    }

    void open(Kind k, const Event& e) {
        kind = k;
        so_far.clear();
        id = random_id(k == THINKING ? "rs_" : k == TEXT ? "msg_" : "fc_");
        tool = nullptr;
        if (k == CALL) {
            call_id = e.id;
            name = e.text;
            const auto t = std::find_if(r.tools.begin(), r.tools.end(), [&](const Tool& t) { return t.name == name; });
            if (t != r.tools.end()) tool = &*t;
        }
        event("response.output_item.added", {{"output_index", index()}, {"item", item("in_progress")}});
        const Json at = {{"item_id", id}, {"output_index", index()}};
        if (k == THINKING && r.summary)
            event("response.reasoning_summary_part.added",
                  with(at, {{"summary_index", 0}, {"part", {{"type", "summary_text"}, {"text", ""}}}}));
        if (k == THINKING && !r.summary)
            event("response.content_part.added",
                  with(at, {{"content_index", 0}, {"part", {{"type", "reasoning_text"}, {"text", ""}}}}));
        if (k == TEXT) event("response.content_part.added", with(at, {{"content_index", 0}, {"part", part()}}));
    }

    void close(const char* status) {
        if (kind == NOTHING) return;
        const Json at = {{"item_id", id}, {"output_index", index()}};
        if (kind == THINKING && r.summary) {
            const Json here = with(at, {{"summary_index", 0}});
            event("response.reasoning_summary_text.done", with(here, {{"text", so_far}}));
            event("response.reasoning_summary_part.done",
                  with(here, {{"part", {{"type", "summary_text"}, {"text", so_far}}}}));
        } else if (kind == THINKING) {
            const Json here = with(at, {{"content_index", 0}});
            event("response.reasoning_text.done", with(here, {{"text", so_far}}));
            event("response.content_part.done", with(here, {{"part", {{"type", "reasoning_text"}, {"text", so_far}}}}));
        } else if (kind == TEXT) {
            const Json here = with(at, {{"content_index", 0}});
            event("response.output_text.done", with(here, {{"text", so_far}, {"logprobs", Json::array()}}));
            event("response.content_part.done", with(here, {{"part", part()}}));
        } else if (tool && tool->plain) {
            event("response.custom_tool_call_input.delta", with(at, {{"delta", input()}}));
            event("response.custom_tool_call_input.done", with(at, {{"input", input()}}));
        } else
            event("response.function_call_arguments.done", with(at, {{"name", name}, {"arguments", so_far}}));
        const Json done = item(status);
        event("response.output_item.done", {{"output_index", index()}, {"item", done}});
        output.push_back(done);
        kind = NOTHING;
    }

    static Json with(Json a, const Json& b) {
        a.update(b);
        return a;
    }

    Json response(const char* status, const Outcome* o = nullptr) const {
        Json j = {{"id", response_id},
                  {"object", "response"},
                  {"created_at", created},
                  {"status", status},
                  {"error", nullptr},
                  {"incomplete_details", nullptr},
                  {"instructions", nullptr},
                  {"metadata", Json::object()},
                  {"model", model},
                  {"output", output},
                  {"parallel_tool_calls", !r.one_call},
                  {"previous_response_id", nullptr},
                  {"store", false},
                  {"tool_choice", r.must_call ? "required" : "auto"},
                  {"tools", Json::array()},
                  {"text", {{"format", {{"type", "text"}}}}},
                  {"usage", nullptr}};
        if (r.temperature) j["temperature"] = *r.temperature;
        if (r.top_p) j["top_p"] = *r.top_p;
        if (!o) return j;
        if (o->reason == Outcome::LENGTH) j["incomplete_details"] = {{"reason", "max_output_tokens"}};
        j["usage"] = {{"input_tokens", o->prompt},
                      {"input_tokens_details", {{"cached_tokens", o->known}, {"cache_write_tokens", 0}}},
                      {"output_tokens", o->written},
                      {"output_tokens_details", {{"reasoning_tokens", o->thought}}},
                      {"total_tokens", o->prompt + o->written}};
        return j;
    }

    const Request& r;
    std::string model, response_id = random_id("resp_");
    int64_t created = std::time(nullptr);
    int number = 0;
    std::string out;             // events that nobody has taken yet
    Json output = Json::array(); // finished items
    // the item that is being written
    Kind kind = NOTHING;
    std::string id, so_far, call_id, name;
    const Tool* tool = nullptr;
};

} // namespace

Request parse(const Json& b) {
    Request r;
    r.call_prefix = "call_";
    if (has(b, "instructions")) {
        Message m;
        m.role = Message::SYSTEM;
        content(b["instructions"], m);
        r.messages.push_back(std::move(m));
    }
    if (b.at("input").is_string()) {
        r.messages.emplace_back();
        r.messages.back().text = b["input"];
    } else {
        Conversation c(r.messages);
        for (auto& item : b["input"]) c.add(item);
    }
    if (r.messages.empty()) throw BadRequest("input is empty");
    if (has(b, "tools"))
        for (auto& t : b["tools"]) add_tool(t, nullptr, r.tools);
    if (has(b, "tool_choice")) {
        const Json& c = b["tool_choice"];
        const std::string type = c.is_object() ? c.value("type", "") : "";
        if (c == "none")
            r.tools.clear();
        else if (c == "required")
            r.must_call = true;
        else if (type == "function" || type == "custom") {
            r.must_call = true;
            r.must_name = full_name(c);
        } else if (type == "allowed_tools") {
            r.must_call = c.value("mode", "") == "required";
            std::erase_if(r.tools, [&](const Tool& t) {
                return std::none_of(c.at("tools").begin(), c.at("tools").end(),
                                    [&](const Json& x) { return has(x, "name") && full_name(x) == t.name; });
            });
        } else if (c != "auto")
            throw BadRequest("this tool_choice is not supported");
    }
    if (has(b, "parallel_tool_calls")) r.one_call = !b["parallel_tool_calls"].get<bool>();
    if (has(b, "max_output_tokens")) r.most = limit(b["max_output_tokens"]);
    if (has(b, "temperature")) r.temperature = b["temperature"].get<float>();
    if (has(b, "top_p")) r.top_p = b["top_p"].get<float>();
    if (has(b, "stream")) r.stream = b["stream"];
    if (has(b, "reasoning")) {
        const Json& x = b["reasoning"];
        if (has(x, "effort")) r.effort = openai::effort(x["effort"]);
        r.summary = has(x, "summary") && x["summary"] != "none";
    }
    // what would change the answer is refused, not ignored
    for (const char* key : {"previous_response_id", "conversation", "prompt"})
        if (has(b, key))
            throw BadRequest(std::string(key) + ": this server keeps no answers. Send the whole conversation");
    if (has(b, "background") && b["background"] != false) throw BadRequest("background answers are not supported");
    if (has(b, "text") && has(b["text"], "format")) prescribe(r, b["text"]["format"]);
    if (has(b, "top_logprobs") && b["top_logprobs"] != 0) throw BadRequest("logprobs are not supported");
    return r;
}

std::unique_ptr<Writer> writer(const Request& r, const std::string& model) {
    return std::make_unique<ItemWriter>(r, model);
}

} // namespace tridrake::responses
