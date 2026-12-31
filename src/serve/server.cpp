#include "serve/server.h"
#include "serve/answer.h"
#include "serve/api.h"
#include "serve/page.h"
#include <httplib.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <semaphore>
#include <thread>

namespace tridrake {

Places::Place::Place(Places& all, size_t bytes) : all(all), taken(bytes) {
    std::lock_guard<std::mutex> hold(all.lock);
    if (!all.places || bytes > all.bytes) throw Busy();
    --all.places;
    all.bytes -= bytes;
}

Places::Place::~Place() {
    std::lock_guard<std::mutex> hold(all.lock);
    ++all.places;
    all.bytes += taken;
}

void Places::Place::resize(size_t to) {
    std::lock_guard<std::mutex> hold(all.lock);
    if (to > all.bytes + taken) throw Busy();
    all.bytes = all.bytes + taken - to;
    taken = to;
}

void Job::put(const Event& e) {
    {
        std::lock_guard<std::mutex> hold(lock);
        events.push_back(e);
    }
    changed.notify_all();
}

void Job::finish() {
    {
        std::lock_guard<std::mutex> hold(lock);
        over = true;
    }
    changed.notify_all();
}

bool Job::wait(int ms, std::vector<Event>& news) {
    std::unique_lock<std::mutex> hold(lock);
    changed.wait_for(hold, std::chrono::milliseconds(ms), [&] { return over || !events.empty(); });
    news.clear();
    news.swap(events);
    return over;
}

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = char(tolower((unsigned char) c));
    return s;
}

// is "name:port" this computer? Containers reach it under Docker's name for it.
bool local_host(const std::string& host) {
    std::string name = lower(host);
    const size_t bracket = name.find(']'), colon = name.find(':', bracket == std::string::npos ? 0 : bracket);
    if (colon != std::string::npos) name.resize(colon);
    // names that end in .localhost never leave the computer; desktop programs made with Tauri come from tauri.localhost
    return name == "localhost" || name.ends_with(".localhost") || name == "127.0.0.1" || name == "[::1]" ||
           name == "host.docker.internal";
}

// May a page or program of this origin use the server? Programs outside a browser send none. Web pages cannot pretend to have another
// scheme than http and https, so everything else is an installed application or extension.
bool friendly_origin(const std::string& origin) {
    if (origin == "null") return false; // a page that hides where it comes from
    const std::string s = lower(origin);
    for (const char* scheme : {"http://", "https://"})
        if (s.rfind(scheme, 0) == 0) return local_host(s.substr(strlen(scheme)));
    return true;
}

// Compares every character even after a difference: how long it takes tells nothing about the key.
bool same_key(const std::string& given, const std::string& key) {
    unsigned char wrong = given.size() != key.size();
    for (size_t i = 0; i < given.size(); ++i) wrong |= given[i] ^ key[i % key.size()];
    return !wrong;
}

// Coding tools look for these words to know that they have to shorten the conversation
BadRequest too_long(int tokens, int room) {
    return BadRequest("prompt is too long: " + std::to_string(tokens) + " tokens > " + std::to_string(room) +
                          " maximum",
                      BadRequest::TOO_LONG);
}

// Unpacking takes several times the memory of what arrived, so only a few do it at the same time. The others sleep until it is their turn.
class Turn {
public:
    static constexpr int MOST = 2; // with one, a short request would have to wait for a long one

    explicit Turn(std::counting_semaphore<MOST>& s) : s(s) { s.acquire(); }

    ~Turn() { s.release(); }

    Turn(const Turn&) = delete;

private:
    std::counting_semaphore<MOST>& s;
};

} // namespace

struct Server::Http {
    explicit Http(Server& s) : s(s) {
        set_up(v4);
        set_up(v6);
    }

    void set_up(httplib::Server& h);
    bool listen(int port);
    void close();

    static Api api_of(const httplib::Request& q) {
        if (q.path.rfind("/v1/messages", 0) == 0 || q.has_header("anthropic-version")) return ANTHROPIC;
        return q.path == "/v1/responses" || q.path == "/responses" ? RESPONSES : OPENAI;
    }

    bool welcome(const httplib::Request& q) const; // does it come from where it may come from?
    bool has_key(const httplib::Request& q) const; // or needs none

    void refuse(const httplib::Request& q, httplib::Response& a, int status, const std::string& why,
                BadRequest::Kind kind = BadRequest::OTHER);
    // Takes a request in. Throws Busy and BadRequest. nullptr: it did not arrive as a whole, and the status of the answer is set
    std::shared_ptr<Job> read(const httplib::Request& q, const httplib::ContentReader& body);
    void answer(const httplib::Request& q, httplib::Response& a, const httplib::ContentReader& body);
    void count(const httplib::Request& q, httplib::Response& a, const httplib::ContentReader& body);
    void models(const httplib::Request& q, httplib::Response& a);
    void page(const httplib::Request& q, httplib::Response& a);

    std::unique_ptr<Writer> writer(Api api, const Job& job) const {
        return api == ANTHROPIC   ? anthropic::writer(job.request, s.settings.model)
               : api == RESPONSES ? responses::writer(job.request, s.settings.model)
                                  : openai::writer(job.request, s.settings.model);
    }

    static void send(httplib::Response& a, int status, const Json& j) {
        a.status = status;
        a.set_content(compact(j),
                      "application/json; charset=utf-8"); // Windows PowerShell takes it for Latin-1 otherwise
    }

    Server& s;
    // "localhost" means ::1 to many programs, and Windows needs two seconds to tell them that nobody listens there
    httplib::Server v4, v6;
    std::thread threads[2];
    std::counting_semaphore<Turn::MOST> unpacking{Turn::MOST};
};

// A web page must not use the server through the browser of somebody who only looks at that page.
bool Server::Http::welcome(const httplib::Request& q) const {
    const std::string host = q.get_header_value("Host"), origin = q.get_header_value("Origin");
    // Other machines reach us under names that we do not know. A page that gives us a name of its own (DNS rebinding) still lacks the key.
    const bool open = s.settings.host != THIS_COMPUTER;
    if (!open && q.has_header("Host") && !local_host(host)) return false;
    if (!q.has_header("Origin") || friendly_origin(origin)) return true;
    return open && !host.empty() && lower(origin) == "http://" + lower(host); // our own page
}

bool Server::Http::has_key(const httplib::Request& q) const {
    const std::string& key = s.settings.key;
    if (key.empty()) return true;
    // the page has to be there before it can ask for the key, and it contains nothing secret
    if ((q.method == "GET" || q.method == "HEAD") && (q.path == "/health" || page_file(q.path))) return true;
    const std::string bearer = q.get_header_value("Authorization"); // OpenAI's way; the other one is Anthropic's
    return same_key(q.get_header_value("x-api-key"), key) ||
           (lower(bearer.substr(0, 7)) == "bearer " && same_key(bearer.substr(7), key));
}

void Server::Http::refuse(const httplib::Request& q, httplib::Response& a, int status, const std::string& why,
                          BadRequest::Kind kind) {
    std::string line = "refused " + q.method + " " + q.path + ": " + why;
    for (char& c : line)
        if ((unsigned char) c < 32 || c == 127) c = '?'; // any web page can choose the path: no commands to the console
    s.settings.log(line);
    if (api_of(q) == ANTHROPIC) {
        const std::string id = random_id("req_");
        a.set_header("request-id", id);
        send(a, status, anthropic::error(status, why, kind, id));
    } else
        send(a, status, openai::error(status, why, kind));
}

std::shared_ptr<Job> Server::Http::read(const httplib::Request& q, const httplib::ContentReader& content) {
    if (q.is_multipart_form_data()) throw BadRequest("the body is not a JSON object");
    auto job = std::make_shared<Job>();
    const size_t length = q.get_header_value_u64("Content-Length", BODY); // who does not say it may send the most
    try {
        job->place = std::make_unique<Places::Place>(s.places, std::min(length, BODY));
    } catch (const Busy&) {
        // Read and thrown away: a client that is still sending would miss the answer.
        content([](const char*, size_t) { return true; });
        throw;
    }
    std::string text;
    if (!content([&](const char* p, size_t n) {
            text.append(p, n);
            return true;
        }))
        return nullptr;
    job->place->resize(text.size());

    const Turn turn(unpacking);
    if (too_deep(text)) throw BadRequest("the JSON is nested too deeply");
    Json body = Json::parse(text, nullptr, false);
    if (!body.is_object()) throw BadRequest("the body is not a JSON object");
    Request& r = job->request;
    try {
        const Api api = api_of(q);
        r = api == ANTHROPIC ? anthropic::parse(body) : api == RESPONSES ? responses::parse(body) : openai::parse(body);
    } catch (const nlohmann::json::exception& e) {
        throw BadRequest(std::string("a field is missing or has the wrong type: ") + e.what());
    }
    const Request& d = s.settings.defaults;
    if (!r.effort) r.effort = d.effort;
    if (!r.temperature) r.temperature = d.temperature;
    if (!r.top_p) r.top_p = d.top_p;
    if (!r.top_k) r.top_k = d.top_k;
    if (!r.seed) r.seed = d.seed;
    // 0 means "all of them" to most programs; beyond the first thousand no token has a chance
    if (r.top_k) r.top_k = *r.top_k == 0 ? 1000 : std::min(*r.top_k, 1000);
    std::erase(r.stop, "");
    if (r.must_call && r.tools.empty()) throw BadRequest("tool_choice asks for a tool, but there are none");
    if (!r.must_name.empty() &&
        std::none_of(r.tools.begin(), r.tools.end(), [&](const Tool& t) { return t.name == r.must_name; }))
        throw BadRequest("tool_choice names an unknown tool \"" + r.must_name + "\"");
    int pieces = 0;
    s.transcript.look_at_pictures(r, [&](const Shown& p) { // small files can be large pictures
        pieces += p.seen.picture.pieces();
        if (pieces >= s.settings.context) throw too_long(pieces, s.settings.context);
        if (p.seen.pixels) job->place->grow(p.seen.pixels->rgb.size());
    });
    job->prompt = s.transcript.prompt(r, &job->instructions);
    return job;
}

void Server::Http::count(const httplib::Request& q, httplib::Response& a, const httplib::ContentReader& body) {
    if (const auto job = read(q, body)) send(a, 200, {{"input_tokens", job->prompt.size()}});
}

void Server::Http::answer(const httplib::Request& q, httplib::Response& a, const httplib::ContentReader& body) {
    const auto job = read(q, body);
    if (!job) return;
    const int n = (int) job->prompt.size(), room = s.settings.context;
    if (n >= room) throw too_long(n, room);
    job->request.most = std::clamp(job->request.most, 0, room - n);
    {
        std::lock_guard<std::mutex> hold(s.lock);
        if (s.closing) return refuse(q, a, 503, "the server is closing");
        s.queue.push_back(job);
    }
    s.arrived.notify_one();
    std::shared_ptr<Writer> w = writer(api_of(q), *job);
    if (!job->request.stream) {
        std::vector<Event> news;
        while (!job->wait(500, news))
            if (s.closing || q.is_connection_closed()) job->cancel = true;
        if (!job->error.empty()) return refuse(q, a, s.closing ? 503 : 500, job->error);
        if (api_of(q) == ANTHROPIC) a.set_header("request-id", random_id("req_"));
        return send(a, 200, w->whole(job->answer, job->outcome));
    }
    if (api_of(q) == ANTHROPIC) a.set_header("request-id", random_id("req_"));
    a.set_header("Cache-Control", "no-cache");
    a.set_chunked_content_provider(
        "text/event-stream",
        [this, job, w, started = false, quiet = 0](size_t, httplib::DataSink& sink) mutable {
            std::vector<Event> news;
            std::string out;
            if (!started) {
                started = true;
                out = w->start((int) job->prompt.size());
                return sink.write(out.data(), out.size());
            }
            const bool over = job->wait(500, news);
            if (s.closing || !sink.is_writable()) job->cancel = true;
            for (auto& e : news) out += w->add(e);
            if (over) out += job->error.empty() ? w->end(job->outcome) : w->failed(job->error);
            if (out.empty() && ++quiet >= 20) out = w->alive(); // every 10 s: some clients give up otherwise
            if (!out.empty()) quiet = 0;
            if (!out.empty() && !sink.write(out.data(), out.size())) return false;
            if (over) sink.done();
            return true;
        },
        [job](bool complete) {
            if (!complete) job->cancel = true;
        });
}

void Server::Http::models(const httplib::Request& q, httplib::Response& a) {
    const std::string& id = s.settings.model;
    Json m;
    if (api_of(q) == ANTHROPIC)
        m = {{"type", "model"},
             {"id", id},
             {"display_name", id},
             {"created_at", "2026-01-01T00:00:00Z"},
             {"max_input_tokens", s.settings.context},
             {"max_tokens", s.settings.context}};
    else
        m = {{"id", id},
             {"object", "model"},
             {"created", 1767225600},
             {"owned_by", "tridrake"},
             {"context_length", s.settings.context},
             {"architecture", // the names are OpenRouter's
              {{"input_modalities", s.settings.pictures ? Json::array({"text", "image"}) : Json::array({"text"})},
               {"output_modalities", Json::array({"text"})}}},
             {"default_reasoning_effort", openai::name_of(s.settings.defaults.effort.value_or(Chat::Effort::high))}};
    if (q.path != "/v1/models") {
        if (q.path != "/v1/models/" + id) return refuse(q, a, 404, "the only model here is " + id);
        return send(a, 200, m);
    }
    Json all = {{"object", "list"}, {"data", Json::array({m})}};
    if (api_of(q) == ANTHROPIC)
        all = {{"data", Json::array({m})}, {"has_more", false}, {"first_id", id}, {"last_id", id}};
    send(a, 200, all);
}

// the chat page, for people
void Server::Http::page(const httplib::Request& q, httplib::Response& a) {
    const PageFile* const f = page_file(q.path);
    if (!f) return refuse(q, a, 404, "there is nothing at " + q.path);
    if (q.path == "/") {
        // programs only want to know whether somebody is there
        if (q.get_header_value("Accept").find("text/html") == std::string::npos)
            return a.set_content("TriDrake is running\n", "text/plain");
        // The browser keeps the chats by address. With one address there is one list of them.
        const std::string host = lower(q.get_header_value("Host"));
        if (host.rfind("localhost", 0) == 0 || host.rfind("[::1]", 0) == 0)
            return a.set_redirect("http://127.0.0.1:" + std::to_string(s.settings.port) + "/");
    }
    // The page consists of its own files only: whatever the model writes, it cannot load or send anything elsewhere. The one exception is the search
    // service, which page.js asks only if the user has turned web search on.
    a.set_header("Content-Security-Policy",
                 "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self' https://mcp.exa.ai; "
                 "base-uri 'none'; form-action 'none'; frame-ancestors 'none'");
    a.set_header("X-Content-Type-Options", "nosniff");
    a.set_header("Referrer-Policy", "no-referrer");
    a.set_header("Cache-Control", "no-cache"); // the next version of TriDrake brings another page
    a.set_content(f->text.data(), f->text.size(), f->type);
}

void Server::Http::set_up(httplib::Server& h) {
    using httplib::Request;
    using httplib::Response;
    h.new_task_queue = [] {
        return new httplib::ThreadPool(2, THREADS, CONNECTIONS);
    };
    h.set_tcp_nodelay(true); // small pieces go out at once
    h.set_payload_max_length(BODY);
    h.set_write_timeout(60);                 // a program may be busy with what it has got
    h.set_socket_options([](socket_t sock) { // no second program on the same port
        const BOOL yes = TRUE;
        setsockopt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &yes, sizeof yes);
    });
    h.set_pre_routing_handler([this](const Request& q, Response& a) {
        if (!welcome(q)) {
            refuse(q, a, 403,
                   s.settings.host == THIS_COMPUTER ? "only programs and pages of this computer may use this server"
                                                    : "web pages from elsewhere may not use this server");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (q.has_header("Origin")) {
            a.set_header("Access-Control-Allow-Origin", q.get_header_value("Origin"));
            a.set_header("Vary", "Origin");
        }
        if (q.method != "OPTIONS") { // browsers ask that without the key
            if (has_key(q)) return httplib::Server::HandlerResponse::Unhandled;
            a.set_header("WWW-Authenticate", "Bearer");
            refuse(q, a, 401, "the API key is missing or wrong: it is the one that TriDrake was started with (--api-key)");
            return httplib::Server::HandlerResponse::Handled;
        }
        a.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        const std::string wanted = q.get_header_value("Access-Control-Request-Headers");
        a.set_header("Access-Control-Allow-Headers", wanted.empty() ? "content-type, authorization" : wanted);
        a.set_header("Access-Control-Max-Age", "600");
        a.status = 204;
        return httplib::Server::HandlerResponse::Handled;
    });
    h.set_exception_handler([this](const Request& q, Response& a, std::exception_ptr p) {
        try {
            std::rethrow_exception(p);
        } catch (const BadRequest& e) {
            refuse(q, a, 400, e.what(), e.kind);
        } catch (const Busy& e) {
            refuse(q, a, api_of(q) == ANTHROPIC ? 529 : 503, e.what()); // the first is Anthropic's own number for it
        } catch (const std::exception& e) {
            refuse(q, a, 500, e.what());
        } catch (...) {
            refuse(q, a, 500, "unknown error");
        }
    });
    h.set_error_handler([this](const Request& q, Response& a) {
        if (!a.body.empty()) return;
        const int status = a.status;
        refuse(q, a, status,
               status == 404   ? "there is nothing at " + q.path
               : status == 413 ? "the request is too large"
                               : "HTTP error " + std::to_string(status));
    });
    // these get the body only when they ask for it
    using httplib::ContentReader;
    auto post = [this](const Request& q, Response& a, const ContentReader& body) {
        answer(q, a, body);
    };
    h.Post("/v1/chat/completions", post);
    h.Post("/chat/completions", post); // some clients leave out the version
    h.Post("/v1/responses", post);
    h.Post("/responses", post);
    h.Post("/v1/messages", post);
    h.Post("/v1/messages/count_tokens",
           [this](const Request& q, Response& a, const ContentReader& body) { count(q, a, body); });
    h.Get(R"(/v1/models(/.*)?)", [this](const Request& q, Response& a) { models(q, a); });
    h.Get("/health", [](const Request&, Response& a) { send(a, 200, {{"status", "ok"}}); });
    h.Get(R"(/([a-z]+\.(js|css|svg|ico)|pdfjs/[A-Za-z0-9._-]+)?)", [this](const Request& q, Response& a) { page(q, a); });
}

bool Server::Http::listen(int port) {
    const std::string& host = s.settings.host;
    if (host != THIS_COMPUTER && s.settings.key.empty()) return false;
    if (port) {
        if (!v4.bind_to_port(host, port)) return false;
    } else if ((port = v4.bind_to_any_port(host)) <= 0)
        return false;
    s.settings.port = port;
    threads[0] = std::thread([this] { v4.listen_after_bind(); });
    if ((host == THIS_COMPUTER || host == EVERYWHERE) && v6.bind_to_port("::1", port))
        threads[1] = std::thread([this] { v6.listen_after_bind(); });
    return true;
}

void Server::Http::close() {
    httplib::Server* const servers[] = {&v4, &v6};
    for (int i = 0; i < 2; ++i) {
        if (!threads[i].joinable()) continue;
        servers[i]->wait_until_ready();
        servers[i]->stop();
        threads[i].join();
    }
}

Server::Server(Settings settings, Transcript::Encode encode, std::function<void(Job&)> work, Transcript::Look look)
    : settings(std::move(settings)), transcript(std::move(encode), std::move(look)), work(std::move(work)),
      http(std::make_unique<Http>(*this)), places(QUEUE + 1, this->settings.memory) {} // one is being answered

Server::~Server() {
    closing = true;
    http->close();
}

bool Server::open() {
    return http->listen(settings.port);
}

void Server::run(const std::atomic<bool>& stop) {
    std::thread watch([&] {
        stop.wait(false);
        {
            std::lock_guard<std::mutex> hold(lock);
            closing = true; // the clients' threads now cancel what is being worked on
        }
        arrived.notify_all();
    });
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> hold(lock);
            while (!arrived.wait_for(hold, std::chrono::seconds(10), [&] { return closing || !queue.empty(); }))
                if (settings.idle) {
                    hold.unlock();
                    settings.idle();
                    hold.lock();
                }
            if (queue.empty()) break;
            job = queue.front();
            queue.pop_front();
        }
        if (closing)
            job->error = "the server is closing";
        else if (!job->cancel) {
            try {
                work(*job);
            } catch (const std::exception& e) {
                job->error = e.what();
            }
            // After a stop text the model has written more than the client gets to see. Put back, that would be in the conversation again.
            if (!job->ids.empty() && job->outcome.reason != Outcome::STOP_TEXT)
                transcript.remember(job->prompt, job->answer, job->ids);
        }
        job->finish();
    }
    watch.join();
    http->close();
}

} // namespace tridrake
