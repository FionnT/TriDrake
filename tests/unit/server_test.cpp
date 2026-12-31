// The server over a real connection, with a stand-in for the model
#include "serve/addresses.h"
#include "serve/answer.h"
#include "serve/server.h"
#include "test.h"
#include <httplib.h>
#include <algorithm>
#include <chrono>
#include <thread>

using namespace tridrake;

namespace {

std::vector<int> encode(const std::string& s, bool) {
    return {s.begin(), s.end()};
}

struct Running {
    std::atomic<bool> stop{false};
    std::atomic<int> cancelled{0}, worked{0};
    Server server;
    std::string host;
    std::thread thread;

    explicit Running(int context = 1000, const std::string& host = Server::THIS_COMPUTER, const std::string& key = "")
        : server({.host = host, .key = key, .port = 0, .context = context, .model = "m", .defaults = {}}, encode,
                 [this](Job& j) { work(j); }),
          host(host) {
        CHECK(server.open());
        thread = std::thread([this] { server.run(stop); });
    }

    ~Running() { end(); }

    void end() {
        stop = true;
        stop.notify_all();
        if (thread.joinable()) thread.join();
    }

    // says the last message back, word by word; "wait" takes until the client leaves
    void work(Job& j) {
        ++worked;
        const std::string text = j.request.messages.back().text;
        if (text == "fail") throw std::runtime_error("it broke");
        if (text == "wait") {
            j.put({Event::TEXT, "Hold"});
            while (!j.cancel) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ++cancelled;
            return;
        }
        if (j.request.progress) j.put({Event::READING, "", "", 40, 10, 5});
        j.put({Event::TEXT, text.substr(0, 3)});
        j.put({Event::TEXT, text.substr(3)});
        j.answer.text = text;
        j.ids = {1, 2, 3};
        j.outcome.prompt = (int) j.prompt.size();
        j.outcome.written = 3;
    }

    httplib::Client client() { return httplib::Client(host, server.port()); }
};

std::string chat(const std::string& text, const std::string& more = "") {
    return R"({"model": "x", "messages": [{"role": "user", "content": ")" + text + "\"}]" + more + "}";
}

const char* const CHAT = "/v1/chat/completions";
const char* const JSON = "application/json";

// a server that lets everybody wait until it is told to answer
struct Slow {
    std::atomic<bool> stop{false}, go{false};
    std::atomic<int> unpacked{0}, looked{0}; // requests with "Hello", and pictures
    Server server;
    std::thread thread;

    // every picture has so many pieces, and bytes of pixels
    Slow(size_t memory, int pieces, size_t pixels)
        : server(
              {.port = 0, .context = 1000, .model = "m", .pictures = true, .memory = memory, .defaults = {}},
              [this](const std::string& s, bool marks) {
                  unpacked += s.find("Hello") != std::string::npos;
                  return encode(s, marks);
              },
              [this](Job& j) {
                  go.wait(false);
                  j.answer.text = "Done";
              },
              [=, this](Shown& p) {
                  ++looked;
                  p.seen = {{FIRST_PIECE, pieces, 1, ""},
                            std::make_shared<Image>(Image{1, 1, std::vector<uint8_t>(pixels)})};
              }) {
        CHECK(server.open());
        thread = std::thread([this] { server.run(stop); });
    }

    ~Slow() {
        answer();
        stop = true;
        stop.notify_all();
        thread.join();
    }

    void answer() {
        go = true;
        go.notify_all();
    }

    httplib::Client client() { return httplib::Client(Server::THIS_COMPUTER, server.port()); }
};

// "Hello" and pictures, whose files have so many bytes in base64
std::string with_pictures(int n, size_t bytes) {
    Json content = Json::array({{{"type", "text"}, {"text", "Hello"}}});
    for (int i = 0; i < n; ++i)
        content.push_back(
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + std::string(bytes, 'A')}}}});
    return compact({{"messages", Json::array({{{"role", "user"}, {"content", content}}})}});
}

template <class F> bool soon(F&& f, int seconds = 3) {
    for (int i = 0; i < seconds * 200 && !f(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return f();
}

} // namespace

TEST(server_answers_in_both_formats) {
    Running s;
    auto c = s.client();
    auto a = c.Post(CHAT, chat("Hello you"), JSON);
    CHECK(a && a->status == 200 && Json::parse(a->body)["choices"][0]["message"]["content"] == "Hello you");
    a = c.Post(CHAT, chat("Hello you", R"(, "stream": true)"), JSON);
    CHECK(a && a->status == 200 && a->get_header_value("Content-Type") == "text/event-stream");
    CHECK(a && a->body.find("\"content\":\"Hel\"") != std::string::npos &&
          a->body.find("\"content\":\"lo you\"") != std::string::npos);
    CHECK(a && a->body.find("data: [DONE]\n\n") != std::string::npos);
    a = c.Post("/v1/messages", chat("Hello you", R"(, "max_tokens": 5)"), JSON);
    CHECK(a && a->status == 200 && Json::parse(a->body)["content"][0]["text"] == "Hello you" &&
          a->has_header("request-id"));
    a = c.Post("/v1/messages", chat("Hello you", R"(, "max_tokens": 5, "stream": true)"), JSON);
    CHECK(a && a->body.rfind("event: message_start\n", 0) == 0 &&
          a->body.find("event: message_stop\n") != std::string::npos);
    a = c.Post("/v1/responses", R"({"input": "Hello you"})", JSON);
    CHECK(a && a->status == 200 && Json::parse(a->body)["output"][0]["content"][0]["text"] == "Hello you");
    a = c.Post("/v1/responses", R"({"input": "Hello you", "stream": true})", JSON);
    CHECK(a && a->body.rfind("event: response.created\n", 0) == 0 &&
          a->body.find("event: response.completed\n") != std::string::npos);
    a = c.Post("/v1/messages/count_tokens", chat("Hello you"), JSON);
    CHECK(a && a->status == 200 && Json::parse(a->body)["input_tokens"] > 9);
    a = c.Get("/v1/models");
    CHECK(a && Json::parse(a->body)["data"][0]["id"] == "m");
    a = c.Get("/v1/models/m", httplib::Headers{{"anthropic-version", "2026-10-21"}});
    CHECK(a && Json::parse(a->body)["max_input_tokens"] == 1000);
    // "localhost" may mean the newer address
    httplib::Client six("::1", s.server.port());
    a = six.Get("/health");
    CHECK(a && a->status == 200);
}

TEST(server_tells_how_far_it_has_read) {
    Running s;
    auto c = s.client();
    auto a = c.Post(CHAT, chat("Hello", R"(, "stream": true, "return_progress": true)"), JSON);
    CHECK(a && a->body.find(R"("prompt_progress":{"total":)") != std::string::npos &&
          a->body.find(R"("cache":10,"processed":40,"time_ms":5})") != std::string::npos);
    a = c.Post(CHAT, chat("Hello", R"(, "stream": true)"), JSON);
    CHECK(a && a->body.find("prompt_progress") == std::string::npos); // only for those who ask
    a = c.Post(CHAT, chat("Hello", R"(, "return_progress": true)"), JSON);
    CHECK(a && a->status == 200);
}

TEST(server_shows_a_page_to_people) {
    Running s;
    auto c = s.client();
    const httplib::Headers browser = {{"Accept", "text/html,application/xhtml+xml"}};
    auto a = c.Get("/", browser);
    CHECK(a && a->status == 200 && a->get_header_value("Content-Type") == "text/html; charset=utf-8");
    CHECK(a && a->body.rfind("<!doctype html>\n", 0) == 0 && a->body.ends_with("</html>\n"));
    // whatever the model writes, the page can neither load nor send anything elsewhere, and no other page can put it in a frame. The one address is
    // that of the search service, which page.js asks only if the user wants it
    const std::string rules = a ? a->get_header_value("Content-Security-Policy") : "";
    CHECK(rules.rfind("default-src 'none'; script-src 'self'; style-src 'self';", 0) == 0);
    CHECK(rules.find("connect-src 'self' https://mcp.exa.ai; ") != std::string::npos &&
          rules.find("frame-ancestors 'none'") != std::string::npos);
    CHECK(rules.find("unsafe") == std::string::npos && rules.find("http") == rules.rfind("http"));
    for (const char* f : {"/page.js", "/markdown.js", "/documents.js", "/page.css"}) {
        a = c.Get(f);
        CHECK(a && a->status == 200 && a->body.size() > 2000 && a->body.back() == '\n');
        CHECK(a && a->get_header_value("X-Content-Type-Options") == "nosniff");
    }
    // the icon that the page names is there; the old name is not used again, because browsers still have the old picture under it
    a = c.Get("/dragons.svg");
    CHECK(a && a->status == 200 && a->get_header_value("Content-Type") == "image/svg+xml" && a->body.find("#ef390c") != std::string::npos);
    a = c.Get("/", browser);
    CHECK(a && a->body.find("rel=\"icon\" href=\"/dragons.svg\"") != std::string::npos);
    a = c.Get("/icon.svg");
    CHECK(a && a->status == 404);
    a = c.Get("/favicon.ico");
    CHECK(a && a->status == 200 && a->get_header_value("Content-Type") == "image/svg+xml");
    // PDF.js is a part of the program, whole and unchanged
    for (const auto& [f, type, size] : {std::tuple{"/pdfjs/pdf.min.mjs", "text/javascript; charset=utf-8", 537769u},
                                        {"/pdfjs/pdf.worker.min.mjs", "text/javascript; charset=utf-8", 1327591u},
                                        {"/pdfjs/UniGB-UCS2-H.bcmap", "application/octet-stream", 0u}}) {
        a = c.Get(f);
        CHECK(a && a->status == 200 && a->get_header_value("Content-Type") == type && (size ? a->body.size() == size : a->body.size() > 1000));
    }
    a = c.Get("/pdfjs/other.bcmap");
    CHECK(a && a->status == 404);
    a = c.Get("/other.js");
    CHECK(a && a->status == 404);
    a = c.Get("/", httplib::Headers{{"Accept", "text/html"}, {"Origin", "https://example.com"}});
    CHECK(a && a->status == 403);
    a = c.Get("/"); // programs only ask whether somebody is there
    CHECK(a && a->status == 200 && a->body == "TriDrake is running\n");
    // the browser keeps the chats by address, so there should be only one
    a = c.Get("/", httplib::Headers{{"Accept", "text/html"}, {"Host", "localhost:" + std::to_string(s.server.port())}});
    CHECK(a && a->status == 302 &&
          a->get_header_value("Location") == "http://127.0.0.1:" + std::to_string(s.server.port()) + "/");
}

TEST(server_says_what_is_wrong) {
    Running s(300);
    auto c = s.client();
    auto a = c.Post(CHAT, "{", JSON);
    CHECK(a && a->status == 400 && Json::parse(a->body)["error"]["type"] == "invalid_request_error");
    a = c.Post(CHAT, R"({"messages": 5})", JSON);
    CHECK(a && a->status == 400);
    a = c.Post(CHAT, std::string(100000, '['), JSON);
    CHECK(a && a->status == 400);
    a = c.Post(CHAT, chat(std::string(400, 'x')), JSON);
    CHECK(a && a->status == 400 && Json::parse(a->body)["error"]["code"] == "context_length_exceeded");
    a = c.Post("/v1/messages", chat(std::string(400, 'x'), R"(, "stream": true)"), JSON);
    CHECK(a && a->status == 400 &&
          Json::parse(a->body)["error"]["message"].get<std::string>().rfind("prompt is too long: ", 0) == 0);
    // the tool runner of Anthropic's packages looks for this code to send whole conversations from then on
    a = c.Post("/v1/messages", chat("Hi", R"(, "thread": {"type": "create"})"), JSON);
    CHECK(a && a->status == 400 &&
          Json::parse(a->body)["error"]["details"]["error_code"] == "thread_unsupported_request");
    a = c.Post("/v1/messages", chat("fail"), JSON);
    CHECK(a && a->status == 500 && Json::parse(a->body)["error"]["type"] == "api_error");
    a = c.Post(CHAT, chat("fail", R"(, "stream": true)"), JSON);
    CHECK(a && a->body.find("it broke") != std::string::npos);
    a = c.Get("/v1/nothing");
    CHECK(a && a->status == 404 && Json::parse(a->body)["error"]["message"] == "there is nothing at /v1/nothing");
}

TEST(server_refuses_strange_web_pages) {
    Running s;
    auto c = s.client();
    auto status = [&](const httplib::Headers& h) {
        const auto a = c.Post(CHAT, h, chat("Hello"), JSON);
        return a ? a->status : 0;
    };
    CHECK(status({{"Origin", "https://example.com"}}) == 403);
    CHECK(status({{"Origin", "http://localhost.example.com"}}) == 403);
    CHECK(status({{"Origin", "null"}}) == 403);
    CHECK(status({{"Host", "example.com:8484"}}) == 403); // a name that suddenly points to this computer
    CHECK(s.worked == 0);
    CHECK(status({{"Origin", "http://localhost:3000"}}) == 200);
    CHECK(status({{"Origin", "vscode-webview://abc"}}) == 200);
    CHECK(status({{"Origin", "http://tauri.localhost"}}) == 200);
    CHECK(status({{"Origin", "http://xlocalhost"}}) == 403);
    CHECK(status({{"Host", "host.docker.internal:8484"}}) == 200);
    const auto a =
        c.Options(CHAT, {{"Origin", "http://127.0.0.1:3000"}, {"Access-Control-Request-Headers", "x-api-key"}});
    CHECK(a && a->status == 204 && a->get_header_value("Access-Control-Allow-Origin") == "http://127.0.0.1:3000");
    CHECK(a && a->get_header_value("Access-Control-Allow-Headers") == "x-api-key");
}

// 127.0.0.2 is an address that only this computer reaches, but the server treats it like one of the network. So Windows' firewall asks nobody.
TEST(server_lets_other_machines_in_with_the_key) {
    Running s(1000, "127.0.0.2", "a-good-key");
    auto c = s.client();
    auto status = [&](const httplib::Headers& h) {
        const auto a = c.Post(CHAT, h, chat("Hello"), JSON);
        return a ? a->status : 0;
    };
    CHECK(status({}) == 401);
    for (const char* wrong : {"", "Bearer", "Bearer  a-good-ke", "Bearer a-good-ke", "Bearer a-good-key2",
                              "Bearer A-good-key", "Bearer a-good-keya-good-key", "a-good-key", "Basic a-good-key"})
        CHECK(status({{"Authorization", wrong}}) == 401);
    CHECK(status({{"x-api-key", "another"}}) == 401);
    CHECK(s.worked == 0);
    CHECK(status({{"Authorization", "Bearer a-good-key"}}) == 200);
    CHECK(status({{"authorization", "bearer a-good-key"}}) == 200);
    CHECK(status({{"x-api-key", "a-good-key"}}) == 200);
    CHECK(status({{"x-api-key", "none"}, {"Authorization", "Bearer a-good-key"}}) == 200); // some programs send both

    // the packages of OpenAI and Anthropic know these errors
    auto a = c.Post(CHAT, chat("Hello"), JSON);
    CHECK(a && Json::parse(a->body)["error"]["code"] == "invalid_api_key" && a->has_header("WWW-Authenticate"));
    a = c.Post("/v1/messages", chat("Hello", R"(, "max_tokens": 5)"), JSON);
    CHECK(a && a->status == 401 && Json::parse(a->body)["error"]["type"] == "authentication_error");
    for (const char* path : {"/v1/models", "/v1/models/m", "/nothing"}) {
        a = c.Get(path);
        CHECK(a && a->status == 401);
    }

    // the page can be loaded, so that it can ask for the key
    for (const char* path : {"/", "/page.js", "/health"}) {
        a = c.Get(path);
        CHECK(a && a->status == 200);
    }
    // nobody knows by which name others call this computer, but pages from elsewhere stay out, even with the key
    const httplib::Headers named = {{"Host", "laptop.home:8484"}, {"x-api-key", "a-good-key"}};
    auto with = [&](const char* origin) {
        httplib::Headers h = named;
        h.emplace("Origin", origin);
        return status(h);
    };
    CHECK(status(named) == 200);
    CHECK(with("http://laptop.home:8484") == 200);
    CHECK(with("http://laptop.home:3000") == 403);
    CHECK(with("https://example.com") == 403);
    CHECK(with("null") == 403);
    a = c.Options(CHAT, {{"Host", "laptop.home:8484"},
                         {"Origin", "http://laptop.home:8484"}}); // browsers ask that without the key
    CHECK(a && a->status == 204);
}

TEST(server_with_a_key_for_this_computer_only) {
    Running s(1000, Server::THIS_COMPUTER, "a-good-key");
    auto c = s.client();
    auto a = c.Get("/v1/models");
    CHECK(a && a->status == 401);
    a = c.Get("/v1/models", httplib::Headers{{"x-api-key", "a-good-key"}});
    CHECK(a && a->status == 200);
    a = c.Get("/v1/models", httplib::Headers{{"x-api-key", "a-good-key"}, {"Host", "laptop.home:8484"}});
    CHECK(a && a->status == 403);
}

TEST(server_does_not_open_to_others_without_a_key) {
    Server s({.host = "127.0.0.2", .port = 0, .context = 1000, .model = "m", .defaults = {}}, encode, [](Job&) {});
    CHECK(!s.open());
    Server strange({.host = "192.0.2.1", .key = "a-good-key", .port = 0, .context = 1000, .model = "m", .defaults = {}},
                   encode, [](Job&) {}); // an address for examples, which no computer has
    CHECK(!strange.open());
    for (const std::string& a : network_addresses())
        CHECK(a.find("127.") != 0 && std::count(a.begin(), a.end(), '.') == 3);
}

TEST(server_stops_working_when_the_client_leaves) {
    Running s;
    // in the middle of a stream
    auto c = s.client();
    c.Post(CHAT, httplib::Headers{}, chat("wait", R"(, "stream": true)"), JSON,
           [](const char* p, size_t n) { return std::string(p, n).find("Hold") == std::string::npos; });
    while (s.cancelled < 1) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    // while waiting for a whole answer
    auto d = s.client();
    d.set_read_timeout(std::chrono::milliseconds(300));
    CHECK(!d.Post("/v1/messages", chat("wait"), JSON));
    auto e = s.client();
    const auto a = e.Post(CHAT, chat("Next"), JSON); // comes to its turn only after both have ended
    CHECK(a && a->status == 200 && s.cancelled == 2);
}

TEST(server_works_on_one_request_at_a_time_and_ends_in_the_middle) {
    auto s = std::make_unique<Running>();
    std::vector<std::thread> clients;
    std::atomic<int> good{0};
    for (int i = 0; i < 12; ++i)
        clients.emplace_back([&, i] {
            auto c = s->client();
            const auto a = c.Post(CHAT, chat("Client " + std::to_string(i)), JSON);
            good += a && a->status == 200 &&
                    Json::parse(a->body)["choices"][0]["message"]["content"] == "Client " + std::to_string(i);
        });
    for (auto& t : clients) t.join();
    CHECK(good == 12);
    std::thread late([&] {
        auto c = s->client();
        c.Post(CHAT, chat("wait"), JSON);
    });
    while (s->worked < 13) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto t = std::chrono::steady_clock::now();
    s->end();
    late.join();
    CHECK(std::chrono::steady_clock::now() - t < std::chrono::seconds(5));
}

TEST(server_says_that_it_is_busy_before_it_unpacks_anything) {
    Slow s(size_t(2) << 30, 1, 3072);
    constexpr int MOST = int(Server::QUEUE) + 1; // one of them is being answered
    std::atomic<int> good{0};
    std::vector<std::thread> clients;
    for (int i = 0; i < MOST; ++i)
        clients.emplace_back([&] {
            const auto a = s.client().Post(CHAT, chat("Hello"), JSON);
            good += a && a->status == 200;
        });
    CHECK(soon([&] { return s.unpacked == MOST; }));
    // much more than fits into the connection: the client has to get the answer although it is still sending
    const std::string large = with_pictures(1, 8 << 20);
    auto c = s.client();
    for (const char* path : {CHAT, "/v1/responses"}) {
        const auto a = c.Post(path, large, JSON);
        CHECK(a && a->status == 503 && Json::parse(a->body)["error"]["type"] == "server_error");
        CHECK(a && Json::parse(a->body)["error"]["message"].get<std::string>().find("busy") != std::string::npos);
    }
    for (const char* path : {"/v1/messages", "/v1/messages/count_tokens"}) {
        const auto a = c.Post(path, large, JSON);
        CHECK(a && a->status == 529 && Json::parse(a->body)["error"]["type"] == "overloaded_error");
    }
    CHECK(s.unpacked == MOST && s.looked == 0);
    for (const char* path : {"/health", "/v1/models", "/page.js"}) { // short answers go on
        const auto a = c.Get(path);
        CHECK(a && a->status == 200);
    }
    s.answer();
    for (auto& t : clients) t.join();
    CHECK(good == MOST);
    const auto a = c.Post(CHAT, chat("Hello"), JSON);
    CHECK(a && a->status == 200);
}

TEST(server_ends_while_many_wait) {
    Running s;
    std::atomic<int> told{0};
    std::atomic<bool> ending{false};
    std::vector<std::thread> clients;
    for (size_t i = 0; i <= Server::QUEUE; ++i)
        clients.emplace_back([&] {
            auto a = s.client().Post(CHAT, chat("wait"), JSON);
            // the question below takes a place for a moment too, and may have been first
            while (a && a->status == 503 && !ending) a = s.client().Post(CHAT, chat("wait"), JSON);
            told += a && a->status == 503;
        });
    CHECK(soon([&] {
        const auto a = s.client().Post("/v1/messages/count_tokens", chat("Hello"), JSON);
        return a && a->status == 529;
    }));
    const auto t = std::chrono::steady_clock::now();
    ending = true;
    s.end();
    for (auto& c : clients) c.join();
    CHECK(std::chrono::steady_clock::now() - t < std::chrono::seconds(5));
    CHECK(told == (int) Server::QUEUE); // all but the one that was being answered
}

TEST(server_counts_the_memory_of_requests_that_wait) {
    Slow s(1000000, 10, 600000); // room for the pixels of one picture
    std::atomic<int> first{0};
    std::thread waits([&] {
        const auto a = s.client().Post(CHAT, with_pictures(1, 400), JSON);
        first = a ? a->status : -1;
    });
    CHECK(soon([&] { return s.unpacked == 1; }));
    auto c = s.client();
    auto a = c.Post(CHAT, with_pictures(1, 400), JSON);
    CHECK(a && a->status == 503 && s.unpacked == 1);
    a = c.Post(CHAT, with_pictures(1, 800000), JSON); // already the file is too much
    CHECK(a && a->status == 503 && s.looked == 2);
    a = c.Post("/v1/messages/count_tokens", chat("Hello"), JSON);
    CHECK(a && a->status == 200);
    s.answer();
    waits.join();
    CHECK(first == 200);
    CHECK(soon([&] { // the first one gives its room back
        const auto b = c.Post(CHAT, with_pictures(1, 400), JSON);
        return b && b->status == 200;
    }));
}

TEST(server_unpacks_no_more_pictures_than_the_context_holds) {
    Slow s(size_t(2) << 30, 600, 3072);
    s.answer();
    const auto a = s.client().Post(CHAT, with_pictures(9, 400), JSON);
    CHECK(a && a->status == 400 && s.looked == 2 && s.unpacked == 0);
    CHECK(a && Json::parse(a->body)["error"]["message"] == "prompt is too long: 1200 tokens > 1000 maximum");
}

TEST(server_takes_requests_of_unknown_length) {
    Running s;
    const std::string body = chat("Hello you");
    const auto a = s.client().Post(
        CHAT,
        [&](size_t, httplib::DataSink& sink) {
            sink.write(body.data(), body.size());
            sink.done();
            return true;
        },
        JSON);
    CHECK(a && a->status == 200 && Json::parse(a->body)["choices"][0]["message"]["content"] == "Hello you");
}

// Connections that say nothing keep a thread for five seconds. What waits behind them must not grow without end.
TEST(server_closes_connections_beyond_those_that_may_wait) {
    Running s;
    constexpr int MORE = 20, MOST = int(Server::THREADS + Server::CONNECTIONS);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons((u_short) s.server.port());
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    std::vector<WSAPOLLFD> all;
    for (int i = 0; i < MOST + MORE; ++i) {
        const SOCKET x = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(x != INVALID_SOCKET && !connect(x, (const sockaddr*) &to, sizeof to));
        all.push_back({x, POLLIN, 0});
    }
    // the server sends nothing either, so only an end can be read
    CHECK(soon([&] { return WSAPoll(all.data(), (ULONG) all.size(), 0) >= MORE; }));
    for (auto& x : all) closesocket(x.fd);
    CHECK(soon([&] { // and then it is there for others again
        const auto a = s.client().Get("/health");
        return a && a->status == 200;
    }));
}

// A stand-in that writes given pieces, each of them one token of the model
TEST(server_does_not_put_back_what_came_after_a_stop_text) {
    std::atomic<bool> stop{false};
    std::vector<std::string> pieces;
    std::string prompt;
    Server server({.port = 0, .context = 1000, .model = "m", .defaults = {}}, encode, [&](Job& j) {
        prompt.assign(j.prompt.begin(), j.prompt.end());
        AnswerReader r(j.request, false, [&](const Event& e) { j.put(e); });
        for (const std::string& p : pieces) {
            j.ids.insert(j.ids.end(), p.begin(), p.end());
            if (!r.add(p, AnswerReader::NONE)) break;
        }
        r.finish();
        j.answer = r.answer();
        j.outcome.reason = r.stopped() ? Outcome::STOP_TEXT : Outcome::END;
    });
    CHECK(server.open());
    std::thread worker([&] { server.run(stop); });
    httplib::Client c(Server::THIS_COMPUTER, server.port());
    auto post = [&](const Json& body) {
        const auto a = c.Post(CHAT, compact(body), JSON);
        CHECK(a && a->status == 200);
        return a && a->status == 200 ? Json::parse(a->body)["choices"][0]["message"]["content"].get<std::string>() : "";
    };
    // what the client sees of an answer; then `prompt` is that of the next request
    auto answer = [&](std::vector<std::string> p) {
        pieces = std::move(p);
        Json body = Json::parse(chat("Hi", R"(, "stop": ["END"])"));
        const std::string seen = post(body);
        body["messages"].push_back({{"role", "assistant"}, {"content", seen}});
        body["messages"].push_back({{"role", "user"}, {"content", "More"}});
        post(body);
        return seen;
    };
    // within a token, and across several
    using Pieces = std::vector<std::string>;
    for (const Pieces& p : {Pieces{"OK END more"}, Pieces{"OK", " E", "ND mo", "re"}}) {
        CHECK(answer(p) == "OK");
        CHECK(prompt.find("OK") != std::string::npos && prompt.find("END") == std::string::npos);
    }
    // an answer that ended by itself comes back as the model wrote it, with the white space that the client does not get
    CHECK(answer({"\n\nOK", " then \n"}) == "OK then");
    CHECK(prompt.find("\n\nOK then \n") != std::string::npos);
    stop = true;
    stop.notify_all();
    worker.join();
}
