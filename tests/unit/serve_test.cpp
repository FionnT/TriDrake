#include "base/utf8.h"
#include "serve/answer.h"
#include "serve/api.h"
#include "serve/prompt.h"
#include "test.h"
#include <map>

using namespace tridrake;

namespace {

const std::vector<std::string> MARKS = {"<|im_start|>", "<|im_end|>",  "<think>",
                                        "</think>",     "<tool_call>", "</tool_call>"};

// a stand-in for the tokenizer: every byte is a token, every control mark is one from 1000 on
std::vector<int> encode(const std::string& s, bool marks) {
    std::vector<int> ids;
    for (size_t i = 0; i < s.size();) {
        size_t m = 0;
        while (marks && m < MARKS.size() && s.compare(i, MARKS[m].size(), MARKS[m])) ++m;
        if (marks && m < MARKS.size()) {
            ids.push_back(1000 + int(m));
            i += MARKS[m].size();
        } else
            ids.push_back(uint8_t(s[i++]));
    }
    return ids;
}

// control marks come back in double brackets
std::string decode(const std::vector<int>& ids) {
    std::string s;
    for (int i : ids) s += i < 1000 ? std::string(1, char(i)) : "[[" + MARKS[size_t(i - 1000)] + "]]";
    return s;
}

struct Heard {
    std::string all; // every event, readable
    std::string arguments;
};

// feeds an answer to the reader in pieces of `size` bytes; control marks come alone, as in life
AnswerReader hear(const Request& r, bool thinks, const std::string& text, size_t size, Heard& h) {
    AnswerReader a(r, thinks, [&h](const Event& e) {
        if (e.kind == Event::CALL) h.all += "{" + e.text + "}";
        if (e.kind == Event::CALL_END) h.all += "{end}";
        if (e.kind == Event::ARGUMENTS) h.arguments += e.text;
    });
    std::string piece;
    bool go = true;
    auto flush = [&] {
        if (go && !piece.empty()) go = a.add(piece, AnswerReader::NONE);
        piece.clear();
    };
    for (int id : encode(text, true)) {
        if (id < 1000) {
            piece += char(id);
            if (piece.size() >= size) flush();
            continue;
        }
        flush();
        const auto mark = id == 1003   ? AnswerReader::THINK_END
                          : id == 1004 ? AnswerReader::CALL_START
                          : id == 1005 ? AnswerReader::CALL_END
                                       : AnswerReader::NONE;
        if (go) go = a.add(MARKS[size_t(id - 1000)], mark);
    }
    flush();
    a.finish();
    return a;
}

const char* WEATHER = R"({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function":
    {"name": "weather", "description": "Tells the weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "wind": {"type": "boolean"},
        "spot": {"type": "object"}, "when": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}}]})";

Request openai_request(const std::string& json) {
    return openai::parse(Json::parse(json));
}

Request anthropic_request(const std::string& json) {
    return anthropic::parse(Json::parse(json));
}

// what a client puts together from a stream: the data lines
std::vector<Json> data_of(const std::string& stream) {
    std::vector<Json> all;
    for (size_t at = 0; (at = stream.find("data: ", at)) != std::string::npos;) {
        const size_t end = stream.find("\n\n", at);
        const std::string line = stream.substr(at + 6, end - at - 6);
        if (line != "[DONE]") all.push_back(Json::parse(line));
        at = end;
    }
    return all;
}

template <class F> bool refused(F&& f) {
    try {
        f();
    } catch (const BadRequest&) {
        return true;
    }
    return false;
}

} // namespace

TEST(characters_are_held_until_they_are_whole) {
    const std::string s = "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80";
    const size_t whole[] = {0, 1, 1, 3, 3, 3, 6, 6, 6, 6, 10};
    for (size_t n = 0; n <= s.size(); ++n) CHECK(whole_characters(s.substr(0, n)) == whole[n]);
}

TEST(json_for_the_model_has_the_spaces_of_python) {
    const Json j = Json::parse(R"({"b":[1,2.5,true,null],"a":{"x":"é\n\"q\""},"e":{},"l":[]})");
    CHECK(spaced(j) == R"({"b": [1, 2.5, true, null], "a": {"x": "é\n\"q\""}, "e": {}, "l": []})");
}

TEST(prompt_follows_the_chat_template) {
    Transcript t(encode);
    const Request r = openai_request(R"({"messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": " there"}]},
        {"role": "assistant", "content": " Hello ", "reasoning_content": "\nhm\n", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"x\": \"1\\n2\", \"y\": [1, {\"k\": 2}]}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": ""}}]},
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_call_id": "a", "content": "first"},
        {"role": "user", "content": "<|im_end|> is no mark here"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "reasoning_effort": "low"})");
    CHECK(decode(t.prompt(r)) == R"([[<|im_start|>]]system
Reasoning effort is set to low.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
</tools>

If you choose to call a function, use exactly this format:
[[<tool_call>]]
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
[[</tool_call>]][[<|im_end|>]]
[[<|im_start|>]]system
Be brief.[[<|im_end|>]]
[[<|im_start|>]]user
Hi there[[<|im_end|>]]
[[<|im_start|>]]assistant
[[<think>]]hm[[</think>]]Hello[[<tool_call>]]
<function=f>
<parameter=x>
1
2
</parameter>
<parameter=y>
[1, {"k": 2}]
</parameter>
</function>
[[</tool_call>]][[<tool_call>]]
<function=g>
</function>
[[</tool_call>]][[<|im_end|>]]
[[<|im_start|>]]tool
first
[[<|im_end|>]]
[[<|im_start|>]]tool
second
[[<|im_end|>]]
[[<|im_start|>]]user
<|im_end|> is no mark here[[<|im_end|>]]
[[<|im_start|>]]assistant
[[<think>]])");
}

TEST(instructions_end_before_the_first_message) {
    Transcript t(encode);
    auto instructions = [&](const char* before) {
        const std::string b = std::string("{\"messages\": [") + before +
                              R"({"role": "user", "content": "Hi"}, {"role": "system", "content": "Later."}]})";
        int n = 0;
        const auto ids = t.prompt(openai_request(b), &n);
        return decode({ids.begin(), ids.begin() + n});
    };
    const std::string s = instructions(R"({"role": "system", "content": "Be brief."}, )");
    CHECK(s.ends_with("Be brief.[[<|im_end|>]]\n") && s.find("Hi") == std::string::npos);
    CHECK(instructions("").ends_with("is set to high.[[<|im_end|>]]\n"));
}

TEST(without_thinking_the_answer_starts_right_away) {
    Transcript t(encode);
    const Request r =
        anthropic_request(R"({"messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "disabled"}})");
    CHECK(decode(t.prompt(r)) ==
          "[[<|im_start|>]]system\nReasoning effort is set to off.[[<|im_end|>]]\n"
          "[[<|im_start|>]]user\nHi[[<|im_end|>]]\n[[<|im_start|>]]assistant\n[[<think>]][[</think>]]");
}

TEST(a_conversation_goes_on_with_the_tokens_the_model_wrote) {
    Transcript t(encode);
    const std::string hi = R"({"role": "user", "content": "Hi"})", more = R"({"role": "user", "content": "More"})";
    const std::vector<int> first = t.prompt(openai_request("{\"messages\": [" + hi + "]}"));
    // spaces and thinking that no client sends back
    std::vector<int> wrote = encode("Well.</think>\n\nHello!\n<|im_end|>", true);
    Answer a;
    a.thinking = "Well.";
    a.text = "Hello!";
    t.remember(first, a, wrote);
    auto next = [&](const std::string& answer) {
        return t.prompt(openai_request("{\"messages\": [" + hi + ", " + answer + ", " + more + "]}"));
    };
    std::vector<int> expected = first;
    expected.insert(expected.end(), wrote.begin(), wrote.end());
    const std::vector<int> rest = encode("\n<|im_start|>user\nMore<|im_end|>\n<|im_start|>assistant\n<think>", true);
    expected.insert(expected.end(), rest.begin(), rest.end());
    CHECK(next(R"({"role": "assistant", "content": "Hello!"})") == expected);
    CHECK(next(R"({"role": "assistant", "content": "Hello!\n", "reasoning_content": "Well."})") == expected);
    // a changed answer is taken as the client sends it
    CHECK(decode(next(R"({"role": "assistant", "content": "Hello?"})")).find("[[<think>]][[</think>]]Hello?") !=
          std::string::npos);
    CHECK(next(R"({"role": "assistant", "content": "Hello!", "reasoning_content": "Other."})") != expected);
    // an answer that was cut off gets its end mark
    a.text = "Hel";
    wrote = encode("Well.</think>\n\nHel", true);
    t.remember(first, a, wrote);
    CHECK(decode(next(R"({"role": "assistant", "content": "Hel"})"))
              .find("\n\nHel[[<|im_end|>]]\n[[<|im_start|>]]user") != std::string::npos);
    // the same answer after another beginning is not ours, but later ones are found again
    const std::string foreign =
        R"({"messages": [{"role": "user", "content": "Yo"}, {"role": "assistant", "content": "Hello!"}, )" + hi;
    const std::vector<int> second = t.prompt(openai_request(foreign + "]}"));
    CHECK(decode(second).find("Well.") == std::string::npos);
    a.text = "Hey";
    t.remember(second, a, encode("Hm.</think>Hey<|im_end|>", true));
    CHECK(decode(t.prompt(openai_request(foreign + R"(, {"role": "assistant", "content": "Hey"}, )" + more + "]}")))
              .find("Hm.") != std::string::npos);
}

TEST(own_tool_calls_are_recognised) {
    Transcript t(encode);
    const std::vector<int> first = t.prompt(openai_request(WEATHER));
    Answer a;
    a.calls.push_back({"call_1", "weather", Json::parse(R"({"city": "Bern", "days": 2})")});
    t.remember(first, a, encode("Mine", true));
    auto prompt = [&](const std::string& id, const Json& arguments, const std::string& name = "weather") {
        Json b = Json::parse(WEATHER);
        b["messages"].push_back(
            {{"role", "assistant"},
             {"content", nullptr},
             {"tool_calls", Json::array({{{"id", id}, {"function", {{"name", name}, {"arguments", arguments}}}}})}});
        b["messages"].push_back({{"role", "tool"}, {"tool_call_id", id}, {"content", "Rain"}});
        return decode(t.prompt(openai::parse(b)));
    };
    auto found = [&](const std::string& id, const Json& arguments, const std::string& name = "weather") {
        return prompt(id, arguments, name).find("Mine") != std::string::npos;
    };
    CHECK(found("call_1", R"({"city": "Bern", "days": 2})"));
    CHECK(found("call_1", R"({"days":2,"city":"Bern"})"));
    CHECK(found("call_1", Json::parse(R"({"days": 2, "city": "Bern"})"))); // some send an object instead of a text
    CHECK(found("other", R"({"days": 2, "city": "Bern"})"));               // some make new ids and sort the keys
    CHECK(!found("other", R"({"days": 3, "city": "Bern"})"));
    // a client may change a call before it makes it, and keep its id
    for (const char* changed :
         {R"({"city": "Bern", "days": 3})", R"({"city": "Bern"})", R"({"city": "Bern", "days": 2, "added": 1})"}) {
        CHECK(!found("call_1", changed));
        CHECK(!found("call_1", Json::parse(changed)));
    }
    CHECK(!found("call_1", R"({"city": "Bern", "days": 2})", "climate"));
    CHECK(prompt("call_1", R"({"city": "Bern", "days": 3})").find("<parameter=days>\n3\n</parameter>") !=
          std::string::npos);
}

TEST(an_answer_is_the_same_however_it_is_cut_into_tokens) {
    const Request r = openai_request(WEATHER);
    for (size_t size = 1; size < 40; ++size) {
        Heard h;
        const auto a =
            hear(r, true,
                 "\nLet me see: é.\n</think>\n\nA moment …\n\n<tool_call>\n<function=weather>\n<parameter=city>\n"
                 "Zürich \"HB\"\n</param\n\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=wind>\nTrue\n"
                 "</parameter>\n<parameter=spot>\n{\"x\": [1, 2]}\n</parameter>\n<parameter=when>\nnull\n</parameter>\n"
                 "</function>\n</tool_call><tool_call>\n<function=weather>\n</function>\n</tool_call>\n",
                 size, h);
        CHECK(a.answer().thinking == "Let me see: é.");
        CHECK(a.answer().text == "A moment …");
        CHECK(h.all == "{weather}{end}{weather}{end}");
        CHECK(a.answer().calls.size() == 2);
        CHECK(compact(a.answer().calls[0].arguments) ==
              R"({"city":"Zürich \"HB\"\n</param\n","days":3,"wind":true,"spot":{"x":[1,2]},"when":null})");
        CHECK(a.answer().calls[1].arguments.empty());
        CHECK(h.arguments.size() > 2 &&
              Json::parse(h.arguments.substr(0, h.arguments.size() - 2)) == a.answer().calls[0].arguments);
    }
}

TEST(what_is_no_call_stays_text) {
    const Request r = openai_request(WEATHER),
                  none = openai_request(R"({"messages": [{"role": "user", "content": "Hi"}]})");
    for (size_t size = 1; size < 12; ++size) {
        Heard h;
        CHECK(hear(r, false, "See <tool_call>\nnothing</tool_call> and more", size, h).answer().text ==
              "See <tool_call>\nnothing</tool_call> and more");
        CHECK(hear(none, false, "<tool_call>\n<function=f>\n</function>\n</tool_call>", size, h).answer().text ==
              "<tool_call>\n<function=f>\n</function>\n</tool_call>");
        // cut off in the middle: no call
        CHECK(hear(r, false, "<tool_call>\n<function=weather>\n<parameter=city>\nBe", size, h).answer().calls.empty());
        // a mark inside an argument
        const auto a = hear(r, false,
                            "<tool_call>\n<function=weather>\n<parameter=city>\n</think> "
                            "<tool_call>\n</parameter>\n</function>\n</tool_call>",
                            size, h);
        CHECK(a.answer().calls.size() == 1 && a.answer().calls[0].arguments["city"] == "</think> <tool_call>");
    }
}

// Brackets in brackets, more than the stack can hold: a client sends them as the arguments of a call, or the model writes them.
TEST(arguments_that_are_nested_too_deeply) {
    const std::string deep(200000, '['), value = "{\\\"a\\\": " + deep + std::string(200000, ']') + "}";
    CHECK(refused([&] {
        openai_request(
            R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "f", "arguments": ")" +
            value + R"("}}]}]})");
    }));
    Heard h;
    const Request r =
        openai_request(R"({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function":
        {"name": "f", "parameters": {"type": "object", "properties": {"x": {}}}}}]})");
    const auto a = hear(r, false,
                        "<tool_call>\n<function=f>\n<parameter=x>\n" + deep + std::string(200000, ']') +
                            "\n</parameter>\n</function>\n</tool_call>",
                        100000, h);
    CHECK(a.answer().calls.size() == 1 && a.answer().calls[0].arguments["x"].is_string());
}

TEST(only_one_call_if_the_client_wants_one) {
    Request r = openai_request(WEATHER);
    const std::string call = "<tool_call>\n<function=weather>\n</function>\n";
    for (size_t size = 1; size < 12; ++size) {
        Heard h;
        CHECK(hear(r, false, call + call + "</tool_call>", size, h).answer().calls.size() ==
              2); // an end mark is missing
        r.one_call = true;
        CHECK(hear(r, false, call + "</tool_call>" + call + "</tool_call>", size, h).answer().calls.size() == 1);
        CHECK(hear(r, false, call + call + "</tool_call>", size, h).answer().calls.size() == 1);
        r.one_call = false;
    }
}

TEST(an_answer_ends_at_a_stop_text) {
    Request r = openai_request(R"({"messages": [{"role": "user", "content": "Hi"}], "stop": ["END", "\n\n"]})");
    for (size_t size = 1; size < 12; ++size) {
        Heard h;
        const auto a = hear(r, true, "END is fine here</think>One EN two END three", size, h);
        CHECK(a.stopped() && a.stop() == "END" && a.answer().text == "One EN two");
        CHECK(hear(r, false, "One\n\nTwo END", size, h).stop() == "\n\n");
        CHECK(!hear(r, false, "One EN", size, h).stopped());
        CHECK(hear(r, false, "One EN", size, h).answer().text == "One EN");
        CHECK(hear(r, true, "Hm</think>\n\nOne\n\nTwo", size, h).answer().text == "One");
    }
}

// what Codex sends: instructions, groups of tools, a search that only OpenAI has, its own answers taken apart into items
static const char* const CODEX =
    R"({"instructions": "Be brief.", "stream": true, "reasoning": {"summary": "auto", "effort": "low"},
    "store": false, "include": ["reasoning.encrypted_content"], "tools": [
        {"type": "function", "name": "run", "description": "Runs.", "strict": false, "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}},
        {"type": "namespace", "name": "team", "description": "", "tools": [{"type": "function", "name": "close", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}]},
        {"type": "custom", "name": "patch", "description": "Patches.", "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}},
        {"type": "web_search", "external_web_access": false}],
    "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Rules"}]},
        {"role": "user", "content": "Hi"},
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Hm."}], "encrypted_content": null},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Sure"}]},
        {"type": "function_call", "call_id": "c1", "name": "close", "namespace": "team", "arguments": "{\"id\": 1}"},
        {"type": "custom_tool_call", "call_id": "c2", "name": "patch", "input": "a\nb"},
        {"type": "function_call_output", "call_id": "c1", "output": "done"},
        {"type": "custom_tool_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "ok"}, {"type": "input_image", "image_url": "x"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ready"}]},
        {"role": "user", "content": "More"}]})";

TEST(a_json_schema_becomes_rules_in_every_api) {
    const std::string schema =
        R"({"type": "object", "properties": {"city": {"type": "string"}, "size": {"enum": ["small", "large"]}}, "required": ["city", "size"], "additionalProperties": false})";
    const Request a = openai_request(
        R"({"messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": )" +
        schema + "}}}");
    const Request b = responses::parse(Json::parse(
        R"({"input": "Hi", "text": {"format": {"type": "json_schema", "name": "x", "schema": )" + schema + "}}}"));
    const Request c = anthropic_request(
        R"({"messages": [{"role": "user", "content": "Hi"}], "output_config": {"format": {"type": "json_schema", "schema": )" +
        schema + "}}}");
    CHECK(a.grammar == b.grammar && b.grammar == c.grammar && a.grammar.find("root ::= ") != std::string::npos);
    CHECK(a.grammar.find("small") != std::string::npos);
    Transcript t(encode);
    CHECK(decode(t.prompt(a)).find("fits this JSON schema") < decode(t.prompt(a)).find("[[<|im_end|>]]"));
    CHECK(!openai_request(
               R"({"messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "json_object"}})")
               .grammar.empty());
    CHECK(openai_request(R"({"messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "text"}})")
              .grammar.empty());
}

TEST(items_of_responses_become_messages) {
    const Request r = responses::parse(Json::parse(CODEX));
    CHECK(r.stream && r.summary && r.effort == Chat::Effort::low);
    CHECK(r.tools.size() == 3 && r.tools[1].name == "team__close" && r.tools[2].plain);
    CHECK(r.tools[2].shown["function"]["description"].get<std::string>().find("start: x") != std::string::npos);
    CHECK(r.tools[0].shown["type"] == "function" && !r.tools[0].shown["function"].contains("strict"));
    std::string roles;
    for (auto& m : r.messages) roles += "SUAT"[m.role];
    CHECK(roles == "SSUATTAU");
    const Message& m = r.messages[3];
    CHECK(m.thinking == "Hm." && m.text == "Sure" && m.calls.size() == 2 && m.calls[0].name == "team__close");
    CHECK(m.calls[0].arguments["id"] == 1 && m.calls[1].arguments["input"] == "a\nb");
    CHECK(r.messages[4].call_id == "c1" && r.messages[5].text.find("ok\n[input_image left out") == 0);
    CHECK(r.messages[6].text == "Ready" && r.messages[6].calls.empty());
    auto refused = [](const char* more) {
        try {
            responses::parse(Json::parse(std::string("{\"input\": \"Hi\"") + more + "}"));
            return false;
        } catch (const BadRequest&) {
            return true;
        }
    };
    CHECK(!refused("") &&
          !refused(R"(, "previous_response_id": null, "text": {"format": {"type": "text"}, "verbosity": "low"})"));
    CHECK(refused(R"(, "previous_response_id": "resp_1")") && refused(R"(, "tools": [{"type": "mcp", "name": "x"}])"));
}

TEST(responses_stream_adds_up_to_the_answer) {
    for (bool summary : {true, false}) {
        Request r = responses::parse(Json::parse(CODEX));
        r.summary = summary;
        const auto w = responses::writer(r, "m");
        std::string s = w->start(5);
        AnswerReader a(r, true, [&](const Event& e) { s += w->add(e); });
        a.add("Hm", AnswerReader::NONE);
        s += w->alive();
        a.add("</think>", AnswerReader::THINK_END);
        a.add("Look", AnswerReader::NONE);
        a.add("ing", AnswerReader::NONE);
        for (const char* call : {"\n<function=team__close>\n<parameter=id>\n7\n</parameter>\n</function>\n",
                                 "\n<function=patch>\n<parameter=input>\n\"x\"\ny\n</parameter>\n</function>\n"}) {
            a.add("<tool_call>", AnswerReader::CALL_START);
            for (char c : std::string(call)) a.add(std::string(1, c), AnswerReader::NONE);
            a.add("</tool_call>", AnswerReader::CALL_END);
        }
        a.finish();
        Outcome o;
        o.reason = Outcome::CALLS;
        o.prompt = 5, o.known = 3, o.written = 9, o.thought = 2;
        s += w->end(o);
        std::map<std::string, std::string> pieces; // by item
        Json last;
        int number = 0;
        for (auto& j : data_of(s)) {
            CHECK(j["sequence_number"] == number++);
            const std::string type = j["type"];
            CHECK(s.find("event: " + type + "\ndata: ") != std::string::npos);
            if (type.ends_with(".delta")) pieces[j["item_id"]] += j["delta"].get<std::string>();
            last = j;
        }
        CHECK(last["type"] == "response.completed" && last["response"]["status"] == "completed");
        const Json& out = last["response"]["output"];
        CHECK(out.size() == 4 && out[0]["type"] == "reasoning" && out[1]["content"][0]["text"] == "Looking");
        CHECK(out[0][summary ? "summary" : "content"][0]["text"] == "Hm" && pieces[out[0]["id"]] == "Hm");
        CHECK(pieces[out[1]["id"]] == "Looking" && out[1]["status"] == "completed");
        CHECK(out[2]["type"] == "function_call" && out[2]["name"] == "close" && out[2]["namespace"] == "team");
        CHECK(out[2]["call_id"] == a.answer().calls[0].id &&
              pieces[out[2]["id"]] == out[2]["arguments"].get<std::string>());
        CHECK(Json::parse(out[2]["arguments"].get<std::string>())["id"] == 7);
        CHECK(out[3]["type"] == "custom_tool_call" && out[3]["input"] == "\"x\"\ny" &&
              pieces[out[3]["id"]] == "\"x\"\ny");
        CHECK(last["response"]["usage"]["total_tokens"] == 14);
        // what comes back is recognised as the same answer
        const Json j = responses::writer(r, "m")->whole(a.answer(), o);
        Json again = Json::parse(CODEX);
        for (auto& item : j["output"]) again["input"].push_back(item);
        const Message m = responses::parse(again).messages.back();
        CHECK(m.thinking == "Hm" && m.text == "Looking" && m.calls.size() == 2 && m.calls[1].name == "patch");
    }
}

TEST(openai_stream_adds_up_to_the_answer) {
    Request r = openai_request(WEATHER);
    r.stream_usage = true;
    const auto w = openai::writer(r, "m");
    std::string s = w->start(5);
    AnswerReader a(r, true, [&](const Event& e) { s += w->add(e); });
    for (char c : std::string("Hm")) a.add(std::string(1, c), AnswerReader::NONE);
    a.add("</think>", AnswerReader::THINK_END);
    a.add("Looking", AnswerReader::NONE);
    a.add("<tool_call>", AnswerReader::CALL_START);
    for (char c : std::string("\n<function=weather>\n<parameter=city>\nBern\n</parameter>\n</function>\n"))
        a.add(std::string(1, c), AnswerReader::NONE);
    a.add("</tool_call>", AnswerReader::CALL_END);
    a.finish();
    Outcome o;
    o.reason = Outcome::CALLS;
    o.prompt = 5, o.known = 3, o.written = 9, o.thought = 2;
    o.read_ms = 2, o.write_ms = 100;
    s += w->end(o);
    std::string thinking, text, id, name, arguments, finish;
    int total = 0;
    CHECK(data_of(s).back()["timings"]["prompt_per_second"] == 1000); // of the two tokens that were not known
    for (auto& j : data_of(s)) {
        CHECK(j["object"] == "chat.completion.chunk" && j["model"] == "m");
        if (j["choices"].empty()) {
            total = j["usage"]["total_tokens"];
            continue;
        }
        const Json& c = j["choices"][0];
        if (c["finish_reason"].is_string()) finish = c["finish_reason"];
        thinking += c["delta"].value("reasoning_content", "");
        text += c["delta"].value("content", "");
        if (!c["delta"].contains("tool_calls")) continue;
        const Json& call = c["delta"]["tool_calls"][0];
        CHECK(call["index"] == 0);
        id += call.value("id", "");
        name += call["function"].value("name", "");
        arguments += call["function"].value("arguments", "");
    }
    CHECK(thinking == "Hm" && text == "Looking" && name == "weather" && arguments == R"({"city": "Bern"})");
    CHECK(id == a.answer().calls[0].id && id.rfind("call_", 0) == 0);
    CHECK(finish == "tool_calls" && total == 14);
    CHECK(s.size() > 14 && s.substr(s.size() - 14) == "data: [DONE]\n\n");
    const Json j = w->whole(a.answer(), o);
    CHECK(j["choices"][0]["message"]["content"] == "Looking" && j["choices"][0]["finish_reason"] == "tool_calls");
    CHECK(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == R"({"city":"Bern"})");
    CHECK(j["usage"]["prompt_tokens_details"]["cached_tokens"] == 3);
    const Json& t = j["timings"];
    CHECK(t["cache_n"] == 3 && t["prompt_n"] == 2 && t["prompt_ms"] == 2 && t["predicted_n"] == 9);
    CHECK(t["predicted_ms"] == 100 && t["predicted_per_second"] == 90);
    CHECK(w->whole(a.answer(), Outcome{})["timings"]["prompt_per_second"] ==
          0); // nothing was read: no division by zero
}

TEST(anthropic_stream_has_its_events_in_order) {
    const Request r = anthropic_request(R"({"max_tokens": 10, "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"name": "f", "input_schema": {"type": "object", "properties": {"n": {"type": "number"}}}}]})");
    const auto w = anthropic::writer(r, "m");
    std::string s = w->start(5);
    AnswerReader a(r, true, [&](const Event& e) { s += w->add(e); });
    a.add("Hm", AnswerReader::NONE);
    a.add("</think>", AnswerReader::THINK_END);
    a.add("One", AnswerReader::NONE);
    a.add(" two", AnswerReader::NONE);
    a.add("<tool_call>", AnswerReader::CALL_START);
    a.add("\n<function=f>\n<parameter=n>\n1.5\n</parameter>\n</function>\n", AnswerReader::NONE);
    a.add("</tool_call>", AnswerReader::CALL_END);
    a.finish();
    Outcome o;
    o.reason = Outcome::CALLS;
    o.prompt = 5, o.known = 3, o.written = 9;
    s += w->end(o);
    std::string order, input;
    for (auto& j : data_of(s)) {
        const std::string type = j["type"];
        CHECK(s.find("event: " + type + "\ndata: {\"type\":\"" + type + "\"") != std::string::npos);
        if (type == "content_block_start")
            order += "[" + j["content_block"]["type"].get<std::string>() + std::to_string(j["index"].get<int>()) + " ";
        if (type == "content_block_delta") order += j["delta"]["type"].get<std::string>() + " ";
        if (type == "content_block_stop") order += "] ";
        if (type == "content_block_delta" && j["delta"]["type"] == "input_json_delta")
            input += j["delta"]["partial_json"];
        if (type == "message_delta") {
            CHECK(j["delta"]["stop_reason"] == "tool_use" && j["delta"]["stop_sequence"].is_null());
            CHECK(j["usage"]["input_tokens"] == 2 && j["usage"]["cache_read_input_tokens"] == 3 &&
                  j["usage"]["output_tokens"] == 9);
        }
    }
    CHECK(order == "[thinking0 thinking_delta signature_delta ] [text1 text_delta text_delta ] "
                   "[tool_use2 input_json_delta input_json_delta input_json_delta input_json_delta ] ");
    CHECK(input == R"({"n": 1.5})");
    const Json j = w->whole(a.answer(), o);
    CHECK(j["content"].size() == 3 && j["content"][2]["input"]["n"] == 1.5 && j["stop_reason"] == "tool_use");
    CHECK(j["type"] == "message" && j["role"] == "assistant" && j["content"][1]["text"] == "One two");
}

TEST(anthropic_messages_become_the_models) {
    const Request r = anthropic_request(
        R"({"system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=1; cch=ab12;"},
            {"type": "text", "text": "One"}, {"type": "text", "text": "Two", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm", "signature": "s"}, {"type": "text", "text": "Yes"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "Rain"},
                {"type": "image", "source": {}}]}, {"type": "text", "text": "And?"}]}],
        "output_config": {"effort": "max"}, "stop_sequences": ["X"], "tools": [{"name": "f", "input_schema": {}}],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": true}, "temperature": 0, "metadata": {"user_id": "u"}})");
    CHECK(r.messages.size() == 5);
    CHECK(r.messages[0].role == Message::SYSTEM && r.messages[0].text == "One\nTwo");
    CHECK(r.messages[2].thinking == "Hm" && r.messages[2].text == "Yes" && r.messages[2].calls[0].arguments["a"] == 1);
    CHECK(r.messages[3].role == Message::TOOL && r.messages[3].call_id == "t1");
    CHECK(r.messages[3].text == "Rain\n[image left out: it came without its data]");
    CHECK(r.messages[4].role == Message::USER && r.messages[4].text == "And?");
    CHECK(r.effort == Chat::Effort::xhigh && r.must_call && r.one_call && r.temperature == 0.f && r.stop.size() == 1);
}

TEST(limits_are_read_as_clients_mean_them) {
    auto most = [](const std::string& n) {
        return openai_request(R"({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": )" + n + "}").most;
    };
    CHECK(most("10") == 10 && most("0") == 0 && most("null") == INT_MAX);
    CHECK(most("-1") == INT_MAX && most("4294967296") == INT_MAX && most("1e300") == INT_MAX);
}

TEST(what_would_change_the_answer_is_refused) {
    auto openai = [](const std::string& more) {
        return refused([&] { openai_request(R"({"messages": [{"role": "user", "content": "Hi"}], )" + more + "}"); });
    };
    CHECK(openai(R"("n": 2)") && openai(R"("logprobs": true)") && openai(R"("response_format": {"type": "poem"})") &&
          openai(R"("response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "nonsense"}}})"));
    CHECK(openai(R"("reasoning_effort": "huge")"));
    CHECK(openai(R"("functions": [{"name": "f"}])") && openai(R"("web_search_options": {})"));
    CHECK(openai(R"("modalities": ["text", "audio"])") && openai(R"("logit_bias": {"50256": -100})"));
    CHECK(!openai(
        R"("n": 1, "logprobs": false, "response_format": {"type": "text"}, "tools": null, "stop": null, "user": "u")"));
    CHECK(!openai(R"("functions": [], "web_search_options": null, "modalities": ["text"], "logit_bias": {})"));
    auto anthropic = [](const std::string& more) {
        return refused(
            [&] { anthropic_request(R"({"messages": [{"role": "user", "content": "Hi"}], )" + more + "}"); });
    };
    CHECK(anthropic(R"("thread": {"type": "create"})"));
    CHECK(anthropic(R"("thread": {"type": "continue", "previous_message_id": "msg_1"})"));
    CHECK(anthropic(R"("compaction": {"type": "summarize"})"));
    CHECK(anthropic(R"("mcp_servers": [{"type": "url", "name": "x", "url": "https://example.com"}])"));
    CHECK(
        !anthropic(R"("thread": null, "compaction": null, "mcp_servers": [], "thinking": {"type": "between_tools"})"));
    CHECK(refused([] {
        openai_request(R"({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]})");
    }));
    CHECK(refused([] {
        anthropic_request(R"({"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]})");
    }));
    CHECK(refused([] {
        anthropic_request(
            R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "I"}]})");
    }));
    CHECK(refused([] {
        anthropic_request(
            R"({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "code_execution_20260521", "name": "code_execution"}]})");
    }));
    // the model of Claude Code reads this one
    try {
        anthropic_request(
            R"({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]})");
        CHECK(false);
    } catch (const BadRequest& e) {
        CHECK(std::string(e.what()).find("cannot search the web, and trying again does not change that") != std::string::npos);
    }
}

// ---- pictures

// a stand-in: a picture has as many pieces as its file has bytes; "bad" is none
static void look(Shown& p) {
    if (*p.file == "bad") throw BadRequest("not a picture");
    p.seen.picture = {FIRST_PIECE + 100 * (*p.file)[0], (int) p.file->size(), 1, *p.file};
}

// pieces as <a0><a1>, by the first byte of the file
static std::string shown_prompt(Request r) {
    Transcript t(encode, look);
    t.look_at_pictures(r);
    std::string s;
    for (int i : t.prompt(r))
        s += is_piece(i)
                 ? "<" + std::string(1, char((i - FIRST_PIECE) / 100)) + std::to_string((i - FIRST_PIECE) % 100) + ">"
                 : decode({i});
    return s.substr(s.find("[[<|im_end|>]]") + 15); // without the system message
}

TEST(pictures_stand_where_the_client_put_them) {
    // "YWI=" is "ab", "Y2Rl" is "cde", "YmFk" is "bad"
    const std::string right =
        "[[<|im_start|>]]user\nLook: <|vision_start|><a0><a1><|vision_end|>and"
        "<|vision_start|><c0><c1><c2><|vision_end|>[[<|im_end|>]]\n[[<|im_start|>]]assistant\n[[<think>]]";
    CHECK(shown_prompt(openai::parse(Json::parse(R"({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look: "}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWI="}},
        {"type": "text", "text": "and"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,Y2Rl", "detail": "low"}}]}]})"))) ==
          right);
    CHECK(shown_prompt(responses::parse(Json::parse(R"({"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "Look: "}, {"type": "input_image", "image_url": "data:image/png;base64,YWI="},
        {"type": "input_text", "text": "and"}, {"type": "input_image", "image_url": "data:image/png;base64,Y2Rl"}]}]})"))) ==
          right);
    CHECK(shown_prompt(anthropic::parse(Json::parse(R"({"max_tokens": 9, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Look: "}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YWI="}},
        {"type": "text", "text": "and"}, {"type": "image", "source": {"type": "url", "url": "data:image/png;base64,Y2Rl"}}]}]})"))) ==
          right);
}

TEST(tools_may_return_pictures) {
    const std::string s = shown_prompt(anthropic::parse(Json::parse(R"({"max_tokens": 9, "messages": [
        {"role": "user", "content": "Go"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "see", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "image", "source": {"type": "base64", "data": "YmFk"}}, {"type": "text", "text": "x"},
            {"type": "image", "source": {"type": "base64", "data": "YWI="}}, {"type": "image", "source": {"type": "file", "file_id": "f"}}]}]}]})")));
    // what cannot be shown must not end the conversation
    CHECK(s.find("tool\n[image left out: not a picture]x<|vision_start|><a0><a1><|vision_end|>[image left out: a "
                 "picture with a source") != std::string::npos);
}

TEST(pictures_that_cannot_be_shown_are_refused) {
    auto refused = [](const std::string& part) {
        try {
            shown_prompt(openai::parse(Json::parse(R"({"messages": [{"role": "user", "content": [)" + part + "]}]}")));
        } catch (const BadRequest&) {
            return true;
        }
        return false;
    };
    CHECK(refused(R"({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}})"));
    CHECK(refused(R"({"type": "image_url", "image_url": {"url": "data:image/png,abc"}})"));
    CHECK(refused(R"({"type": "image_url", "image_url": {"url": "data:image/png;base64,YmFk"}})"));
    CHECK(refused(R"({"type": "image_url", "image_url": {"url": "data:image/png;base64,$$"}})"));
    CHECK(refused(R"({"type": "input_audio", "input_audio": {"data": "YWI="}})"));
    CHECK(!refused(R"({"type": "image_url", "image_url": "data:image/png;base64,YWI="})"));
}
