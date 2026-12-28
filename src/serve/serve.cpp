#include "serve/serve.h"
#include "run/generate.h"
#include "run/guide.h"
#include "run/prompt_reader.h"
#include "run/sampler.h"
#include "serve/answer.h"
#include "serve/addresses.h"
#include "serve/server.h"
#include <algorithm>
#include <cstdio>
#include <deque>
#include <optional>

namespace tridrake {
namespace {

constexpr const char* MODEL = "qwen4-35b-a3b";

class Worker {
public:
    Worker(Host& host, const Tokenizer& tok, bool quiet, double keep)
        : host(host), tok(tok), quiet(quiet), think_end(id("</think>")), call_start(id("<tool_call>")),
          call_end(id("</tool_call>")),
          reader{*host.engine, host.drafter.get(), host.with_reader ? host.reader.get() : nullptr} {
        reader.marks = 2;
        reader.shelf.most = size_t(keep * 1073741824.);
        if (host.eyes)
            reader.see = [&eyes = *host.eyes](const std::vector<int>& text, int from) {
                return eyes.see(text, from);
            };
    }

    void work(Job& job);

    void idle() { reader.shelf.give_back(); } // other programs may need the memory by now

private:
    int id(const char* mark) const { return tok.encode(mark, true).at(0); }

    Host& host;
    const Tokenizer& tok;
    bool quiet;
    int think_end, call_start, call_end;
    PromptReader reader;
};

void Worker::work(Job& job) {
    const Request& r = job.request;
    Outcome& o = job.outcome;
    o.prompt = (int) job.prompt.size();
    reader.stop = &job.cancel;
    if (r.progress) {
        const double t0 = now_ms();
        reader.progress = [&, t0, last = -1e9](int n) mutable { // the CPU has something to tell six times a second
            const double t = now_ms() - t0;
            if (t - last < 200 && n < o.prompt) return;
            last = t;
            job.put({Event::READING, "", "", n, reader.kept, (int) t});
        };
    }
    if (host.eyes) host.eyes->encoded = 0, host.eyes->ms = 0;
    const bool read = reader.read(job.prompt, job.instructions);
    reader.stop = nullptr;
    reader.progress = nullptr;
    o.known = std::max(0, o.prompt - reader.cpu - reader.fast); // the reader may know more than the engine
    o.read_ms = std::max(0., reader.ms - reader.moving_ms - (host.eyes ? host.eyes->ms : 0));
    if (host.eyes) host.eyes->rest();
    if (!read && !reader.problem.empty()) {
        reader.rest();
        job.error = reader.problem;
        return;
    }
    if (!read) {
        reader.rest();
        if (!quiet) fprintf(stderr, "%d tokens: the client left while they were read\n", o.prompt);
        job.error = "cancelled";
        return;
    }

    const bool thinks = r.effort != Chat::Effort::off;
    AnswerReader answer(r, thinks, [&](const Event& e) { job.put(e); });
    Sampler sampler({r.temperature.value_or(1.f), r.top_k.value_or(20), r.top_p.value_or(0.95f), r.seed.value_or(0)});
    // a call that must be made: its first tokens are given, once the thinking is over
    std::deque<int> given;
    if (r.must_call) {
        given.push_back(call_start);
        for (int t : tok.encode("\n<function=" + (r.must_name.empty() ? "" : r.must_name + ">\n"), false))
            given.push_back(t);
    }
    std::optional<Guide> guide; // for the answer's text, not for thinking and calls
    if (!r.grammar.empty() && !r.must_call) guide.emplace(tok, r.grammar);
    bool thinking = thinks, ended = false, calls = false, begun = false;
    GenerateOptions g;
    g.copy = host.copies ? GenerateOptions::ALWAYS : GenerateOptions::NEVER;
    g.choose = [&](const float* scores) {
        if (!thinking && !given.empty()) {
            const int t = given.front();
            given.pop_front();
            return t;
        }
        if (guide && !thinking && !calls) {
            // instead of the answer the model may also use a tool
            if (!begun && !r.tools.empty() && sampler(scores, N_VOCAB) == call_start) {
                calls = true;
                return call_start;
            }
            begun = true;
            return guide->choose(sampler, scores, N_VOCAB);
        }
        const int t = sampler(scores, N_VOCAB);
        if (t == think_end) thinking = false;
        return t;
    };
    bool counted = thinks;
    g.on_token = [&](int t) {
        reader.before_next();
        ++o.written;
        if (counted) ++o.thought;
        if (t == think_end) counted = false;
        if (tok.ends_text(t)) {
            ended = true;
            return false;
        }
        const auto mark = t == think_end    ? AnswerReader::THINK_END
                          : t == call_start ? AnswerReader::CALL_START
                          : t == call_end   ? AnswerReader::CALL_END
                                            : AnswerReader::NONE;
        return answer.add(host.M.text(t), mark) && !job.cancel;
    };
    const int first = r.most > 0 ? g.choose(host.engine->logits.p) : 0;
    const Generated w = generate(*host.engine, host.drafter.get(), first, r.most, g);
    o.write_ms = w.ms;
    reader.rest();
    if (w.failed) {
        job.error = Model::NO_ROWS;
        return;
    }
    answer.finish();
    job.ids = w.ids;
    job.answer = answer.answer();
    const bool all_calls = ended || (r.one_call && !job.answer.calls.empty());
    o.reason = answer.stopped()                         ? Outcome::STOP_TEXT
               : all_calls && !job.answer.calls.empty() ? Outcome::CALLS
               : ended                                  ? Outcome::END
                                                        : Outcome::LENGTH;
    o.stop = answer.stop();
    if (quiet) return;
    fprintf(stderr, "%d tokens, %d known; ", o.prompt, o.known);
    if (reader.returned) fprintf(stderr, "back to an earlier conversation in %.2f s; ", reader.moving_ms / 1e3);
    if (host.eyes && host.eyes->encoded)
        fprintf(stderr, "%d picture%s encoded on the %s in %.1f s; ", host.eyes->encoded,
                host.eyes->encoded > 1 ? "s" : "", host.eyes->where, host.eyes->ms / 1e3);
    if (reader.cpu) fprintf(stderr, "read %d on the CPU, ", reader.cpu);
    if (reader.fast) fprintf(stderr, "read %d on the %s, ", reader.fast, reader.fast_on);
    if (reader.cpu + reader.fast) fprintf(stderr, "in %.1f s; ", reader.ms / 1e3);
    fprintf(stderr, "wrote %d%s%s in %.1f s, %.1f per second%s\n", o.written, w.on_writer ? " on the " : "",
            w.on_writer ? w.on_writer->name : "", w.ms / 1e3, o.written * 1e3 / std::max(w.ms, 1.),
            job.cancel ? "; the client left" : "");
}

} // namespace

bool serve(Host& host, const Tokenizer& tok, const ServeOptions& o, const std::atomic<bool>& stop) {
    Worker worker(host, tok, o.quiet, o.keep);
    Server::Settings s;
    s.host = o.host;
    s.key = o.key;
    s.port = o.port;
    s.context = host.engine->ctx;
    s.model = MODEL;
    s.pictures = host.eyes != nullptr;
    s.defaults = o.defaults;
    s.idle = [&] {
        worker.idle();
    };
    s.log = [](const std::string& line) {
        fprintf(stderr, "%s\n", line.c_str());
    };
    Server server(
        std::move(s), [&](const std::string& text, bool marks) { return tok.encode(text, marks); },
        [&](Job& job) { worker.work(job); },
        [&](Shown& p) {
            if (!host.eyes)
                throw BadRequest(
                    "this server cannot see pictures: it was started without the picture encoder (--mmproj)");
            if (const std::string s = host.eyes->look(*p.file, p.most, p.seen); !s.empty()) throw BadRequest(s);
        });
    if (!server.open()) {
        if (o.host == Server::THIS_COMPUTER || o.host == Server::EVERYWHERE)
            fprintf(stderr, "port %d is taken; choose another one with --port\n", o.port);
        else
            fprintf(stderr, "cannot listen on %s, port %d: the port is taken, or this computer has no such address\n",
                    o.host.c_str(), o.port);
        return false;
    }
    const bool everywhere = o.host == Server::EVERYWHERE, local = o.host == Server::THIS_COMPUTER;
    const std::string port = ":" + std::to_string(server.port());
    // where this computer finds the server, and where the others do
    const std::string here = "http://" + (everywhere ? Server::THIS_COMPUTER : o.host) + port;
    std::vector<std::string> there;
    if (everywhere)
        for (const std::string& a : network_addresses()) there.push_back("http://" + a + port);
    else if (!local)
        there.push_back(here);
    fprintf(stderr, "chat in your browser: %s\n", here.c_str());
    if (local) fputs("The same address serves other programs on this computer. Ctrl+C ends it.\n", stderr);
    for (const std::string& a : there) fprintf(stderr, "from other machines:  %s\n", a.c_str());
    if (!local)
        fputs("They need your key, and Windows' firewall has to let them in. The connection is not encrypted: use it only\n"
              "in a network that you trust, and never open this port to the internet. Ctrl+C ends the server.\n",
              stderr);
    const std::string base = there.empty() ? here : there[0];
    const char* const key = o.key.empty() ? "any key" : "your key";
    fprintf(stderr,
            "  OpenAI:    base URL %s/v1, %s, model %s\n"
            "  Anthropic: base URL %s, %s, model %s\n",
            base.c_str(), key, MODEL, base.c_str(), key, MODEL);
    server.run(stop);
    return true;
}

} // namespace tridrake
