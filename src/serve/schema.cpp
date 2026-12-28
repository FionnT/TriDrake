// JSON schema to a grammar, with llama.cpp's converter (common/json-schema-to-grammar.cpp)
#include "json-schema-to-grammar.h"
#include <sstream>
#include <string>
#include <vector>

// The converter needs these three from common.cpp, which would bring all of llama.cpp's tools along.
std::string string_join(const std::vector<std::string>& values, const std::string& separator) {
    std::string s;
    for (size_t i = 0; i < values.size(); ++i) s += (i ? separator : "") + values[i];
    return s;
}

std::vector<std::string> string_split(const std::string& s, const std::string& by) {
    std::vector<std::string> v;
    size_t from = 0;
    for (size_t at; (at = s.find(by, from)) != std::string::npos; from = at + by.size())
        v.push_back(s.substr(from, at - from));
    v.push_back(s.substr(from));
    return v;
}

std::string string_repeat(const std::string& s, size_t n) {
    std::string r;
    while (n--) r += s;
    return r;
}

namespace tridrake {

std::string schema_grammar(const std::string& schema) {
    return json_schema_to_grammar(common_json::parse(schema));
}

} // namespace tridrake
