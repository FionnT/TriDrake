// The HTTP side: takes requests from programs, puts them in a queue and sends the answers back, whole or piece by piece.
// It knows nothing about the model. One thread, the one that calls run(), works on one request at a time.
//
// Only this computer can connect, unless `host` says otherwise. Then every request has to bring a key. Web pages from elsewhere that try to use the
// server through the user's browser are refused either way.
#pragma once
#include "serve/prompt.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace tridrake {

// there is no room for a request now; the client may try again later
struct Busy : std::runtime_error {
    Busy() : std::runtime_error("the server is busy: too many other requests are waiting") {}
};

// Room for the requests that the server has taken in, from before their bodies are read until nobody needs them any more
class Places {
public:
    Places(size_t most, size_t bytes) : places(most), bytes(bytes) {}

    // the room of one request. Throws Busy if there is not so much left
    class Place {
    public:
        Place(Places& all, size_t bytes);
        ~Place();
        Place(const Place&) = delete;

        void resize(size_t to);

        void grow(size_t more) { resize(taken + more); }

    private:
        Places& all;
        size_t taken = 0;
    };

private:
    std::mutex lock;
    size_t places, bytes; // that are free
};

// one request on its way through the queue
class Job {
public:
    std::unique_ptr<Places::Place> place;
    Request request;
    std::vector<int> prompt;
    int instructions = 0;            // of them, see Transcript::prompt
    std::atomic<bool> cancel{false}; // nobody waits for the answer any more

    // the worker fills these in
    std::vector<int> ids; // tokens of the answer, as the engine has read them
    Answer answer;
    Outcome outcome;
    std::string error; // if not empty, there is no answer

    void put(const Event& e);
    void finish();
    // for the client's thread: waits up to `ms` for something new; true when the answer is finished
    bool wait(int ms, std::vector<Event>& news);

private:
    std::mutex lock;
    std::condition_variable changed;
    std::vector<Event> events;
    bool over = false;
};

class Server {
public:
    static constexpr const char* THIS_COMPUTER = "127.0.0.1";
    static constexpr const char* EVERYWHERE = "0.0.0.0";

    struct Settings {
        // where to listen: an IPv4 address of this computer. Anything but THIS_COMPUTER lets other machines in and needs a key
        std::string host = THIS_COMPUTER;
        std::string key; // if there is one, requests must bring it. Only the page itself and /health do without
        int port = 8484; // 0 = any free one
        int context = 0; // tokens that fit
        std::string model;
        bool pictures = false; // whether the model can see them
        // Bytes that requests may hold until they are answered, with the pixels of their pictures: five conversations of nothing but pictures at the
        // usual context, or one at the longest
        size_t memory = size_t(2) << 30;
        Request defaults;      // for what a request leaves open: effort, temperature, top_k, top_p, seed
        std::function<void(const std::string&)> log = [](const std::string&) {
        };
        std::function<void()> idle; // called every ten seconds while there is nothing to do, on the thread that works
    };

    Server(Settings s, Transcript::Encode encode, std::function<void(Job&)> work, Transcript::Look look = {});
    ~Server();

    bool open(); // false: the port is taken, the address is not one of this computer, or there is no key though it needs one

    int port() const { return settings.port; }

    void run(const std::atomic<bool>& stop); // answers requests until `stop`

    static constexpr size_t QUEUE = 32;              // requests that may wait
    static constexpr size_t BODY = size_t(64) << 20; // bytes of a request
    // Both for 127.0.0.1 and for ::1. A request that waits needs a thread; the others are there for short answers.
    static constexpr size_t THREADS = QUEUE + 8;
    static constexpr size_t CONNECTIONS = 64; // that may wait for a thread. More are closed at once

private:
    struct Http;

    enum Api { OPENAI, RESPONSES, ANTHROPIC };

    Settings settings;
    Transcript transcript;
    std::function<void(Job&)> work;
    std::unique_ptr<Http> http;
    std::mutex lock;
    std::condition_variable arrived;
    Places places; // the jobs in the queue have theirs here
    std::deque<std::shared_ptr<Job>> queue;
    std::atomic<bool> closing{false};
};

} // namespace tridrake
