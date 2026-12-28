#include "serve/answer.h"
#include "base/utf8.h"
#include <algorithm>
#include <random>

namespace tridrake {

std::string schema_grammar(const std::string& schema); // schema.cpp

void prescribe(Request& r, const Json& f) {
    const std::string type = f.value("type", "text");
    if (type == "text") return;
    if (type == "json_object")
        r.schema = Json{{"type", "object"}};
    else if (type == "json_schema") {
        const Json& s = has(f, "json_schema") ? f["json_schema"] : f; // chat completions have one more layer
        r.schema = s.at("schema");
    } else
        throw BadRequest("unknown format \"" + type + "\" for the answer");
    try {
        r.grammar = schema_grammar(compact(*r.schema));
    } catch (const std::exception& e) {
        throw BadRequest(std::string("this JSON schema is not supported: ") + e.what());
    }
}

std::string random_id(const std::string& prefix) {
    static thread_local std::mt19937_64 random{std::random_device{}()};
    static const char LETTERS[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    std::string s = prefix;
    for (int i = 0; i < 24; ++i) s += LETTERS[random() % 62];
    return s;
}

// how many bytes at the end of s could be the start of `what`
static size_t start_of(const std::string& s, const std::string& what) {
    for (size_t n = std::min(s.size(), what.size() - 1); n > 0; --n)
        if (!s.compare(s.size() - n, n, what, 0, n)) return n;
    return 0;
}

static std::string json_string(const std::string& s) {
    return compact(Json(s));
}

AnswerReader::AnswerReader(const Request& r, bool thinks, std::function<void(const Event&)> emit)
    : r(r), emit(std::move(emit)), state(thinks ? THINKING : TEXT) {}

// Gives away what is held except the last `keep` bytes, half a character and white space at the end, which only counts if more text follows.
void AnswerReader::say(Event::Kind kind, std::string& all, size_t keep) {
    if (all.empty()) {
        size_t n = 0;
        while (n < held.size() && is_space(held[n])) ++n;
        held.erase(0, n);
    }
    size_t n = std::min(whole_characters(held), held.size() - std::min(keep, held.size()));
    while (n > 0 && is_space(held[n - 1])) --n;
    if (!n) return;
    const std::string s = held.substr(0, n);
    held.erase(0, n);
    all += s;
    emit({kind, s});
}

bool AnswerReader::add(const std::string& piece, Mark mark) {
    if (state == THINKING && mark == THINK_END) {
        say(Event::THINKING, done.thinking, 0);
        held.clear();
        state = TEXT;
        return true;
    }
    if ((state == TEXT || state == CALL_OVER) && mark == CALL_START && !r.tools.empty()) {
        if (enough) return false; // the end mark of the only call that is allowed was forgotten
        if (state == TEXT)
            say(Event::TEXT, done.text, 0);
        else
            held.clear();
        gap.swap(held);
        held.clear();
        state = CALL_NAME;
        return true;
    }
    if (mark == CALL_END && (state == PARAMETERS || state == CALL_OVER)) {
        if (state == PARAMETERS) close_call();
        held.clear();
        state = TEXT;
        return !enough;
    }
    held += piece;
    while (step()) {}
    return !found_stop;
}

void AnswerReader::finish() {
    if (found_stop) return;
    if (state == CALL_NAME) not_a_call();
    if (state == THINKING) say(Event::THINKING, done.thinking, 0);
    if (state == TEXT) say(Event::TEXT, done.text, 0);
}

// the model began a call and then wrote something else: show it as it is
void AnswerReader::not_a_call() {
    held = gap + "<tool_call>" + held;
    state = TEXT;
}

bool AnswerReader::step() {
    static const std::string FUNCTION = "<function=", PARAMETER = "<parameter=", END = "</function>",
                             VALUE_END = "</parameter>";
    switch (state) {
    case THINKING:
        say(Event::THINKING, done.thinking, 0);
        return false;
    case TEXT: {
        if (done.text.empty()) held.erase(0, held.find_first_not_of(" \t\r\n")); // before a stop text finds it
        size_t at = std::string::npos, keep = 0;
        for (auto& s : r.stop) {
            const size_t p = held.find(s);
            if (p < at) {
                at = p;
                stop_text = s;
            }
            keep = std::max(keep, start_of(held, s));
        }
        if (at != std::string::npos) {
            held.resize(at);
            keep = 0;
            found_stop = true;
        }
        say(Event::TEXT, done.text, keep);
        return false;
    }
    case CALL_NAME: {
        size_t a = 0;
        while (a < held.size() && is_space(held[a])) ++a;
        if (held.compare(a, FUNCTION.size(), FUNCTION, 0, std::min(held.size() - a, FUNCTION.size()))) {
            not_a_call();
            return true;
        }
        const size_t end = held.find('>', a);
        if (end == std::string::npos) return false;
        call = {random_id(r.call_prefix), trimmed(held.substr(a + FUNCTION.size(), end - a - FUNCTION.size())), {}};
        held.erase(0, end + 1);
        schema = Json::object();
        for (auto& t : r.tools)
            if (t.name == call.name && t.parameters.is_object() && t.parameters.contains("properties"))
                schema = t.parameters["properties"];
        json.clear();
        any = false;
        emit({Event::CALL, call.name, call.id});
        argument("{");
        state = PARAMETERS;
        return true;
    }
    case PARAMETERS: {
        const size_t p = held.find(PARAMETER), e = held.find(END);
        if (e < p) {
            close_call();
            return true;
        }
        const size_t end = p == std::string::npos ? p : held.find('>', p);
        if (end == std::string::npos) return false;
        const std::string name = trimmed(held.substr(p + PARAMETER.size(), end - p - PARAMETER.size()));
        held.erase(0, end + 1);
        open_parameter(name);
        return true;
    }
    case VALUE: {
        if (first_line && !held.empty()) { // the line break after the parameter's name is not part of the value
            if (held[0] == '\n') held.erase(0, 1);
            first_line = false;
        }
        const size_t end = held.find(VALUE_END);
        if (end != std::string::npos) {
            std::string value = held.substr(0, end);
            held.erase(0, end + VALUE_END.size());
            if (!value.empty() && value.back() == '\n') value.pop_back();
            close_parameter(value);
            return true;
        }
        if (type != STRING) return false;
        const size_t keep = std::max(start_of(held, "\n" + VALUE_END), start_of(held, VALUE_END));
        const size_t n = std::min(whole_characters(held), held.size() - keep);
        if (n) {
            const std::string s = json_string(held.substr(0, n));
            held.erase(0, n);
            argument(s.substr(1, s.size() - 2));
        }
        return false;
    }
    case CALL_OVER:
        return false;
    }
    return false;
}

void AnswerReader::argument(const std::string& s) {
    json += s;
    emit({Event::ARGUMENTS, s});
}

// which JSON types a schema allows
static void types_of(const Json& schema, std::vector<std::string>& all) {
    if (!schema.is_object()) return;
    if (const auto t = schema.find("type"); t != schema.end()) {
        if (t->is_string()) all.push_back(t->get<std::string>());
        if (t->is_array())
            for (auto& x : *t)
                if (x.is_string()) all.push_back(x.get<std::string>());
        return;
    }
    if (const auto t = schema.find("enum"); t != schema.end() && t->is_array())
        for (auto& x : *t) all.push_back(x.is_string() ? "string" : "other");
    if (const auto t = schema.find("const"); t != schema.end()) all.push_back(t->is_string() ? "string" : "other");
    for (const char* key : {"anyOf", "oneOf", "allOf"})
        if (const auto t = schema.find(key); t != schema.end() && t->is_array())
            for (auto& x : *t) types_of(x, all);
}

void AnswerReader::open_parameter(const std::string& name) {
    std::vector<std::string> types;
    if (const auto s = schema.find(name); s != schema.end()) types_of(*s, types);
    const size_t strings = size_t(std::count(types.begin(), types.end(), "string"));
    type = types.empty() || strings == types.size() ? STRING : strings ? EITHER : OTHER; // unknown: as it is written
    argument((any ? ", " : "") + json_string(name) + ": " + (type == STRING ? "\"" : ""));
    any = first_line = true;
    state = VALUE;
}

void AnswerReader::close_parameter(std::string value) {
    if (type == STRING) {
        const std::string s = json_string(value);
        argument(s.substr(1));
    } else {
        std::string s = trimmed(value);
        if (s == "True" || s == "False" || s == "None") s = s == "True" ? "true" : s == "False" ? "false" : "null";
        const Json j = too_deep(s) ? Json(Json::value_t::discarded) : Json::parse(s, nullptr, false);
        // what is no JSON stays text: the tool can then say what is wrong with it
        argument(j.is_discarded() || (type == EITHER && j.is_string()) ? json_string(value) : compact(j));
    }
    state = PARAMETERS;
}

void AnswerReader::close_call() {
    held.clear();
    argument("}");
    call.arguments = Json::parse(json);
    done.calls.push_back(call);
    emit({Event::CALL_END, ""});
    enough = r.one_call;
    state = CALL_OVER;
}

} // namespace tridrake
