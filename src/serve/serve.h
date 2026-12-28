// The model behind the server
#pragma once
#include "run/host.h"
#include "run/tokenizer.h"
#include "serve/request.h"
#include <atomic>

namespace tridrake {

struct ServeOptions {
    std::string host = "127.0.0.1", key; // see Server::Settings
    int port = 8484;
    Request defaults;
    bool quiet = false;
    double keep = 4; // GiB for conversations that wait while another one is answered; 0 = the server remembers only one
};

// Answers requests over HTTP on this thread until `stop` is set and stop.notify_all() called. false: it cannot listen there.
bool serve(Host& host, const Tokenizer& tokenizer, const ServeOptions& o, const std::atomic<bool>& stop);

} // namespace tridrake
