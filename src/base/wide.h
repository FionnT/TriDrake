// Windows' texts of 16-bit characters and UTF-8
#pragma once
#include "base/windows.h"
#include <string>
#include <string_view>

namespace tridrake {

inline std::string utf8(std::wstring_view w) {
    std::string s(size_t(WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr)), 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), (int) s.size(), nullptr, nullptr);
    return s;
}

inline std::wstring wide(std::string_view s) {
    std::wstring w(size_t(MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0)), 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), (int) w.size());
    return w;
}

} // namespace tridrake
