// JSON for the server, with nlohmann's library. Objects keep the order of their keys: the model reads and writes them in that order.
#pragma once
#include <climits>
#include <nlohmann/json.hpp>
#include <string>

namespace tridrake {

using Json = nlohmann::ordered_json;

// for clients: no spaces. Bytes that are not UTF-8 become the replacement character.
inline std::string compact(const Json& j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// for the model: with spaces, as Python writes it. The chat template, and so the model's training, uses that form.
std::string spaced(const Json& j);
// JSON inside JSON inside JSON ... would use up the stack. Ask before parsing what a client or the model has written.
bool too_deep(const std::string& json);

// is the field there and not null?
inline bool has(const Json& j, const char* key) {
    const auto x = j.find(key);
    return x != j.end() && !x->is_null();
}

// A limit of tokens. Some clients send -1 for "none", some send more than fits an int.
inline int limit(const Json& j) {
    const double x = j.get<double>();
    return x < 0 || x > 1e9 ? INT_MAX : int(x);
}

} // namespace tridrake
