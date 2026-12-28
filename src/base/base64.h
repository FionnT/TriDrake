// Base64, as pictures come in JSON
#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace tridrake {

// Both alphabets, with or without padding; spaces and line breaks do not count. false: something else is in it
inline bool from_base64(std::string_view s, std::string& out) {
    out.clear();
    out.reserve(s.size() / 4 * 3 + 3);
    uint32_t bits = 0;
    int have = 0;
    bool over = false;
    for (const char c : s) {
        int v;
        if (c >= 'A' && c <= 'Z')
            v = c - 'A';
        else if (c >= 'a' && c <= 'z')
            v = c - 'a' + 26;
        else if (c >= '0' && c <= '9')
            v = c - '0' + 52;
        else if (c == '+' || c == '-')
            v = 62;
        else if (c == '/' || c == '_')
            v = 63;
        else if (c == '=') {
            over = true;
            continue;
        } else if (c == ' ' || c == '\n' || c == '\r' || c == '\t')
            continue;
        else
            return false;
        if (over) return false;
        bits = bits << 6 | uint32_t(v);
        if ((have += 6) >= 8) out.push_back(char(bits >> (have -= 8)));
    }
    return have < 6; // a single character left over says nothing
}

} // namespace tridrake
