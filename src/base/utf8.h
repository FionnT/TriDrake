// UTF-8 text that arrives in pieces
#pragma once
#include <cstdint>
#include <string>

namespace tridrake {

// how many bytes at the start of s are complete characters: a token may end in the middle of one
inline size_t whole_characters(const std::string& s) {
    const size_t n = s.size();
    size_t i = n;
    while (i > 0 && n - i < 4 && (uint8_t(s[i - 1]) & 0xc0) == 0x80)
        --i; // back over continuation bytes to the first byte
    if (!i) return n;
    const uint8_t c = uint8_t(s[i - 1]);
    const size_t need = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    return c >= 0xc0 && n - (i - 1) < need ? i - 1 : n;
}

inline bool is_space(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

inline std::string trimmed(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

} // namespace tridrake
