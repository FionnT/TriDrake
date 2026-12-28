#include "serve/prompt.h"
#include "base/utf8.h"
#include <algorithm>

namespace tridrake {

std::string spaced(const Json& j) {
    std::string s;
    if (j.is_object()) {
        for (const auto& [key, value] : j.items())
            s += (s.empty() ? "" : ", ") + compact(Json(key)) + ": " + spaced(value);
        return "{" + s + "}";
    }
    if (j.is_array()) {
        for (const auto& value : j) s += (s.empty() ? "" : ", ") + spaced(value);
        return "[" + s + "]";
    }
    return compact(j);
}

bool too_deep(const std::string& json) {
    int depth = 0;
    bool text = false;
    for (size_t i = 0; i < json.size(); ++i) {
        const char c = json[i];
        if (text) {
            if (c == '\\')
                ++i;
            else if (c == '"')
                text = false;
        } else if (c == '"')
            text = true;
        else if (c == '{' || c == '[') {
            if (++depth > 200) return true;
        } else if (c == '}' || c == ']')
            --depth;
    }
    return false;
}

namespace {

constexpr uint64_t HASH_START = 14695981039346656037ull;

uint64_t hash_on(uint64_t h, const int* ids, size_t n) { // FNV-1a over whole tokens
    for (size_t i = 0; i < n; ++i) h = (h ^ uint32_t(ids[i])) * 1099511628211ull;
    return h;
}

const char* const EFFORT[] = {"off", "low", "high", "xhigh"};

// the template puts results in the order of the calls, if every result names one
std::vector<const Message*> ordered(const std::vector<Message>& messages) {
    std::vector<const Message*> all;
    for (auto& m : messages) all.push_back(&m);
    const std::vector<ToolCall>* calls = nullptr;
    for (size_t i = 0; i < all.size();) {
        if (all[i]->role != Message::TOOL) {
            if (all[i]->role == Message::ASSISTANT) calls = &all[i]->calls;
            ++i;
            continue;
        }
        size_t end = i;
        while (end < all.size() && all[end]->role == Message::TOOL) ++end;
        auto place = [&](const Message* m) {
            if (!calls || m->call_id.empty()) return -1;
            for (size_t c = 0; c < calls->size(); ++c)
                if ((*calls)[c].id == m->call_id) return int(c);
            return -1;
        };
        if (std::all_of(all.begin() + i, all.begin() + end,
                        [&](const Message* m) { return place(m) >= 0 && m->pictures.empty(); }))
            std::stable_sort(all.begin() + i, all.begin() + end,
                             [&](const Message* a, const Message* b) { return place(a) < place(b); });
        i = end;
    }
    return all;
}

// The same call? Its id does not count: some clients make new ones, and others keep it when the user has changed the call. The model has to see
// the call that was really made.
bool same(const ToolCall& a, const ToolCall& b) {
    if (a.name != b.name) return false;
    // some clients sort the keys: then compared again without their order
    return a.arguments == b.arguments ||
           nlohmann::json::parse(compact(a.arguments)) == nlohmann::json::parse(compact(b.arguments));
}

} // namespace

const Transcript::Written* Transcript::find(uint64_t before, const Message& m) const {
    const std::string text = trimmed(m.text), thinking = trimmed(m.thinking);
    for (auto w = written.rbegin(); w != written.rend(); ++w) {
        if (w->before != before || w->answer.text != text) continue;
        if (!thinking.empty() && thinking != w->answer.thinking) continue;
        if (std::equal(m.calls.begin(), m.calls.end(), w->answer.calls.begin(), w->answer.calls.end(), same))
            return &*w;
    }
    return nullptr;
}

void Transcript::look_at_pictures(Request& r, const std::function<void(const Shown&)>& seen) const {
    for (auto& m : r.messages)
        for (size_t i = 0; i < m.pictures.size();) {
            Shown& p = m.pictures[i];
            try {
                if (!look) throw BadRequest("this server cannot see pictures");
                look(p);
            } catch (const BadRequest& e) {
                if (m.role != Message::TOOL) throw;
                Message remark; // in its place, see leave_out()
                leave_out(remark, "image", e.what());
                const size_t at = p.at;
                m.text.insert(at, remark.text);
                m.pictures.erase(m.pictures.begin() + i);
                for (size_t k = i; k < m.pictures.size(); ++k) m.pictures[k].at += remark.text.size();
                continue;
            }
            p.file.reset(); // the pixels are enough
            if (seen) seen(p);
            ++i;
        }
}

void Transcript::remember(const std::vector<int>& prompt, const Answer& a, const std::vector<int>& ids) {
    const uint64_t before = hash_on(HASH_START, prompt.data(), prompt.size());
    std::lock_guard<std::mutex> hold(lock);
    written.push_back({before, a, ids});
    if (written.size() > MOST) written.pop_front();
}

std::vector<int> Transcript::prompt(const Request& r, int* instructions) {
    std::vector<int> ids;
    auto mark = [&](const std::string& s) { // the template's own text, with control marks
        const auto x = encode(s, true);
        ids.insert(ids.end(), x.begin(), x.end());
    };
    auto text = [&](const std::string& s) { // may contain anything: it must not turn into control marks
        const auto x = encode(s, false);
        ids.insert(ids.end(), x.begin(), x.end());
    };
    auto with_pictures = [&](const std::string& who, const Message& m) {
        size_t at = 0;
        std::string before = who + "\n";
        for (auto& p : m.pictures) {
            text(before + m.text.substr(at, p.at - at));
            mark("<|vision_start|>");
            for (int i = 0; i < p.seen.picture.pieces(); ++i) ids.push_back(p.seen.picture.first + i);
            mark("<|vision_end|>");
            before.clear();
            at = p.at;
        }
        text(before + m.text.substr(at) + (m.role == Message::TOOL ? "\n" : ""));
    };
    const Chat::Effort effort = r.effort.value_or(Chat::Effort::high);
    const std::string opening =
        effort == Chat::Effort::off ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
    const int end = encode("<|im_end|>", true).at(0);

    mark("<|im_start|>");
    std::string first = std::string("system\nReasoning effort is set to ") + EFFORT[int(effort)] + ".";
    if (!r.tools.empty()) {
        first += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (auto& t : r.tools) first += spaced(t.shown) + "\n";
        first += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        text(first);
        mark("<tool_call>");
        text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</"
             "function>\n");
        mark("</tool_call>");
        first.clear();
    }
    if (r.schema)
        first += "\n\n# Response format\n\nThe answer must be one JSON value that fits this JSON schema, and nothing "
                 "else:\n" +
                 spaced(*r.schema);
    if (!first.empty()) text(first);
    mark("<|im_end|>\n");
    if (instructions) *instructions = (int) ids.size();

    std::lock_guard<std::mutex> hold(lock);
    uint64_t hash = HASH_START;
    size_t hashed = 0;
    bool before = true; // the first message
    for (const Message* m : ordered(r.messages)) {
        before = before && m->role == Message::SYSTEM;
        switch (m->role) {
        case Message::SYSTEM:
        case Message::USER:
            mark("<|im_start|>"); // the line break belongs to the text: together with others it may be one token
            with_pictures(m->role == Message::USER ? "user" : "system", *m);
            mark("<|im_end|>\n");
            if (before && instructions) *instructions = (int) ids.size();
            break;
        case Message::TOOL:
            mark("<|im_start|>");
            with_pictures("tool", *m);
            mark("<|im_end|>\n");
            break;
        case Message::ASSISTANT: {
            const size_t start = ids.size();
            mark(opening);
            const uint64_t before = hash_on(hash, &ids[hashed], ids.size() - hashed);
            if (const Written* w = find(before, *m)) {
                hash = before;
                hashed = ids.size();
                ids.insert(ids.end(), w->ids.begin(), w->ids.end());
                if (w->ids.empty() || w->ids.back() != end) ids.push_back(end); // it was cut off
                mark("\n");
                break;
            }
            ids.resize(start); // somebody else's answer, or a changed one
            mark("<|im_start|>assistant\n<think>");
            text(trimmed(m->thinking));
            mark("</think>");
            text(trimmed(m->text));
            for (auto& c : m->calls) {
                mark("<tool_call>");
                std::string s = "\n<function=" + c.name + ">\n";
                for (const auto& [name, value] : c.arguments.items())
                    s += "<parameter=" + name + ">\n" + (value.is_string() ? value.get<std::string>() : spaced(value)) +
                         "\n</parameter>\n";
                text(s + "</function>\n");
                mark("</tool_call>");
            }
            mark("<|im_end|>\n");
            break;
        }
        }
    }
    mark(opening);
    return ids;
}

} // namespace tridrake
