// The APIs the server speaks: requests in their format become a Request, answers go back in it
#pragma once
#include "serve/request.h"
#include <memory>

namespace tridrake {

// writes one answer the way a client expects it
class Writer {
public:
    virtual ~Writer() = default;
    // piece by piece, as server-sent events
    virtual std::string start(int prompt_tokens) = 0;
    virtual std::string add(const Event& e) = 0;
    virtual std::string end(const Outcome& o) = 0;
    virtual std::string alive() = 0; // while there is nothing to say
    virtual std::string failed(const std::string& why) = 0;
    // or all at once
    virtual Json whole(const Answer& a, const Outcome& o) = 0;
};

namespace openai {
Request parse(const Json& body); // both throw BadRequest, or a JSON exception if a field has the wrong type
std::unique_ptr<Writer> writer(const Request& r, const std::string& model);
Json error(int status, const std::string& why, BadRequest::Kind kind);
Chat::Effort effort(const std::string& name);
const char* name_of(Chat::Effort e);
} // namespace openai

namespace responses { // OpenAI's newer API. Errors look as in the older one
Request parse(const Json& body);
std::unique_ptr<Writer> writer(const Request& r, const std::string& model);
} // namespace responses

namespace anthropic {
Request parse(const Json& body);
std::unique_ptr<Writer> writer(const Request& r, const std::string& model);
Json error(int status, const std::string& why, BadRequest::Kind kind, const std::string& request_id);
} // namespace anthropic

} // namespace tridrake
