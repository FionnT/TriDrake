#include "gpu/compiled.h"
#include "base/windows.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace tridrake {
namespace {

namespace fs = std::filesystem;

constexpr char MARK[16] = "TriDrake GPU 01";
constexpr const wchar_t* ENDING = L".gpu-programs";
constexpr uint64_t LARGEST = 64 << 20; // of one program: more can only be a damaged number

uint64_t sum_of(const void* data, size_t bytes, uint64_t sum = 14695981039346656037ull) {
    const auto* p = (const uint8_t*) data;
    for (size_t i = 0; i < bytes; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
    return sum;
}

} // namespace

Compiled::Compiled(std::wstring where, const std::string& what)
    : folder(std::move(where)), about{sum_of(what.data(), what.size()), sum_of(what.data(), what.size(), what.size() + 1)} {
    if (folder.empty()) return;
    wchar_t name[24];
    swprintf(name, std::size(name), L"%016llx", (unsigned long long) about[0]);
    path = (fs::path(folder) / (std::wstring(name) + ENDING)).wstring();
}

std::wstring Compiled::usual_folder() {
    auto variable = [](const wchar_t* name) {
        std::wstring v(GetEnvironmentVariableW(name, nullptr, 0), 0);
        if (!v.empty()) v.resize(GetEnvironmentVariableW(name, v.data(), (DWORD) v.size()));
        return v;
    };
    if (const std::wstring own = variable(L"TRIDRAKE_PROGRAMS"); !own.empty()) return own == L"0" ? L"" : own;
    const std::wstring profile = variable(L"LOCALAPPDATA");
    return profile.empty() ? L"" : profile + L"\\TriDrake\\gpu-programs";
}

// The file: MARK, about, the number of programs, their sizes, the programs, and the sum of everything before
Compiled::Programs Compiled::read(size_t count) const {
    if (path.empty()) return {};
    std::ifstream f(fs::path(path), std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto size = size_t(std::max<std::streamoff>(f.tellg(), 0));
    const size_t head = sizeof MARK + sizeof about + 8 + count * 8;
    if (size < head + 8 || size > head + 8 + count * LARGEST) return {};
    std::vector<uint8_t> all(size);
    f.seekg(0);
    if (!f.read((char*) all.data(), (std::streamsize) size)) return {};
    uint64_t sum = 0, number = 0;
    memcpy(&sum, &all[size - 8], 8);
    memcpy(&number, &all[sizeof MARK + sizeof about], 8);
    if (memcmp(all.data(), MARK, sizeof MARK) || memcmp(&all[sizeof MARK], about, sizeof about) || number != count ||
        sum != sum_of(all.data(), size - 8))
        return {};
    Programs programs;
    size_t at = head;
    for (size_t i = 0; i < count; ++i) {
        uint64_t bytes = 0;
        memcpy(&bytes, &all[head - count * 8 + i * 8], 8);
        if (!bytes || bytes > size - 8 - at) return {};
        programs.emplace_back(all.begin() + (ptrdiff_t) at, all.begin() + ptrdiff_t(at + bytes));
        at += size_t(bytes);
    }
    return at == size - 8 ? programs : Programs();
}

bool Compiled::write(const Programs& programs) const {
    if (path.empty() || programs.empty()) return false;
    std::vector<uint8_t> all;
    auto put = [&](const void* data, size_t bytes) {
        all.insert(all.end(), (const uint8_t*) data, (const uint8_t*) data + bytes);
    };
    const uint64_t number = programs.size();
    put(MARK, sizeof MARK);
    put(about, sizeof about);
    put(&number, 8);
    for (const auto& p : programs) {
        const uint64_t bytes = p.size();
        if (!bytes) return false;
        put(&bytes, 8);
    }
    for (const auto& p : programs) put(p.data(), p.size());
    const uint64_t sum = sum_of(all.data(), all.size());
    put(&sum, 8);

    std::error_code e;
    fs::create_directories(folder, e);
    // Under another name first: another TriDrake may be reading or writing the same file, and this one may be ended in the middle
    const std::wstring part = path + L"." + std::to_wstring(GetCurrentProcessId()) + L".part";
    {
        std::ofstream f(fs::path(part), std::ios::binary | std::ios::trunc);
        f.write((const char*) all.data(), (std::streamsize) all.size());
        f.close();
        if (!f) {
            fs::remove(part, e);
            return false;
        }
    }
    if (!MoveFileExW(part.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        fs::remove(part, e);
        return false;
    }
    // files of former drivers and programs
    std::vector<std::pair<fs::file_time_type, fs::path>> files;
    for (fs::directory_iterator i(folder, e), end; !e && i != end; i.increment(e))
        if (i->path().extension() == ENDING && i->path() != fs::path(path))
            files.push_back({i->last_write_time(e), i->path()});
    std::sort(files.rbegin(), files.rend());
    // The new one stays and is not among them: files written within the same tick of Windows' clock have the same time.
    for (size_t i = KEPT - 1; i < files.size(); ++i) fs::remove(files[i].second, e);
    return true;
}

} // namespace tridrake
