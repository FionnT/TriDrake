#include "run/update.h"
#include "base/options.h"
#include "base/wide.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <optional>
#include <sstream>
#include <thread>
#include <vector>
#include <bcrypt.h>
#include <tlhelp32.h>
#include <winhttp.h>

namespace fs = std::filesystem;

namespace tridrake::update {

static const char* const SKIPPED = "skipped-version.txt";
static const char* const WORK = "tridrake-update"; // the folder for the download, gone afterwards

// ---- versions

struct Number {
    std::array<int, 3> at{};
    bool finished = true; // no beta
};

static std::optional<Number> number(std::string s) {
    if (!s.empty() && s[0] == 'v') s.erase(0, 1);
    Number n;
    int end = 0;
    if (s.empty() || s[0] < '0' || s[0] > '9' ||
        sscanf_s(s.c_str(), "%5d.%5d.%5d%n", &n.at[0], &n.at[1], &n.at[2], &end) != 3 || n.at[1] < 0 || n.at[2] < 0)
        return {};
    n.finished = end == (int) s.size();
    if (!n.finished && s[size_t(end)] != '-') return {};
    return n;
}

static std::string text(const Number& n) {
    return std::to_string(n.at[0]) + "." + std::to_string(n.at[1]) + "." + std::to_string(n.at[2]);
}

bool newer(const std::string& theirs, const std::string& ours) {
    const auto a = number(theirs), b = number(ours);
    return a && b && a->finished && (a->at > b->at || (a->at == b->at && !b->finished));
}

// ---- GitHub

static std::string releases() {
    // tests: a server on this computer in GitHub's place, and no other
    const std::string here = env("TRIDRAKE_TEST_UPDATES", "");
    return here.rfind("http://127.0.0.1:", 0) == 0 ? here : "https://github.com/kylezhu88/TriDrake/releases";
}

std::string page(const std::string& version) {
    return releases() + "/tag/v" + version;
}

struct Handle {
    HINTERNET h = nullptr;

    explicit Handle(HINTERNET h) : h(h) {}

    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }

    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

// One request. to == nullptr: only the head of the answer, and its status and `moved`, where it points to. Returns the status, 0: no answer.
static int request(const std::string& address, int ms, size_t most, std::string* to, std::string* moved) {
    const std::wstring url = wide(address);
    URL_COMPONENTS u{};
    u.dwStructSize = sizeof u;
    wchar_t host[256], path[2048];
    u.lpszHostName = host;
    u.dwHostNameLength = 256;
    u.lpszUrlPath = path;
    u.dwUrlPathLength = 2048;
    if (!WinHttpCrackUrl(url.c_str(), 0, 0, &u)) return 0;
    const Handle session(WinHttpOpen(L"TriDrake", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, nullptr, nullptr, 0));
    if (!session.h) return 0;
    WinHttpSetTimeouts(session.h, ms, ms, ms, ms);
    const Handle connection(WinHttpConnect(session.h, host, u.nPort, 0));
    if (!connection.h) return 0;
    const Handle r(WinHttpOpenRequest(connection.h, to ? L"GET" : L"HEAD", path, nullptr, nullptr, nullptr,
                                      u.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0));
    if (!r.h) return 0;
    if (!to) {
        DWORD stay = WINHTTP_DISABLE_REDIRECTS;
        WinHttpSetOption(r.h, WINHTTP_OPTION_DISABLE_FEATURE, &stay, sizeof stay);
    }
    if (!WinHttpSendRequest(r.h, nullptr, 0, nullptr, 0, 0, 0) || !WinHttpReceiveResponse(r.h, nullptr)) return 0;
    DWORD status = 0, size = sizeof status;
    WinHttpQueryHeaders(r.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr, &status, &size, nullptr);
    if (moved) {
        wchar_t place[2048];
        size = sizeof place;
        if (WinHttpQueryHeaders(r.h, WINHTTP_QUERY_LOCATION, nullptr, place, &size, nullptr))
            *moved = utf8({place, size / sizeof(wchar_t)});
    }
    if (!to) return (int) status;
    to->clear();
    for (char part[65536];;) {
        DWORD n = 0;
        if (!WinHttpReadData(r.h, part, sizeof part, &n) || to->size() + n > most) return 0;
        if (!n) return (int) status;
        to->append(part, n);
    }
}

std::string latest(int ms) {
    // The page of the latest release moves to that of its version. Windows' time limits are for every step alone, so somebody else watches the clock.
    auto answer = std::make_shared<std::promise<std::string>>();
    std::future<std::string> version = answer->get_future();
    std::thread([answer, ms, from = releases()] {
        std::string moved;
        const int status = request(from + "/latest", ms, 0, nullptr, &moved);
        const size_t at = moved.rfind("/tag/");
        std::optional<Number> n;
        if (status >= 300 && status < 400 && at != std::string::npos) n = number(moved.substr(at + 5));
        answer->set_value(n && n->finished ? text(*n) : "");
    }).detach();
    return version.wait_for(std::chrono::milliseconds(ms)) == std::future_status::ready ? version.get() : "";
}

// ---- the folder

static fs::path in(const fs::path& folder, const char* name) {
    return folder / wide(name);
}

static std::string sha256(const std::string& data) {
    uint8_t sum[32];
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, (PUCHAR) data.data(), (ULONG) data.size(), sum, sizeof sum))
        return "";
    std::string s;
    char two[3];
    for (uint8_t b : sum) {
        snprintf(two, sizeof two, "%02x", b);
        s += two;
    }
    return s;
}

static std::string sha256_of(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    std::stringstream all;
    all << f.rdbuf();
    return f ? sha256(all.str()) : "";
}

struct Listed {
    std::string sum;
    fs::path name; // from the package's folder on
};

// Empty: there is no list, or something in it that no package of TriDrake has, such as a way out of its folder or a name of the user's own things.
static std::vector<Listed> list_of(const fs::path& folder) {
    std::ifstream f(in(folder, LIST), std::ios::binary);
    std::vector<Listed> files;
    for (std::string line; std::getline(f, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() < 67 || line.find_first_not_of("0123456789abcdef") != 64 || line.compare(64, 2, "  "))
            return {};
        const std::string name = line.substr(66);
        if (name.find_first_of("\\:") != std::string::npos) return {};
        const fs::path path(wide(name));
        for (const fs::path& part : path)
            if (part == L".." || part == L"." || part.empty() || part.has_root_directory()) return {};
        for (const char* own : {"models", "tridrake.json", PREVIOUS, WORK, SKIPPED, LIST})
            if (!_wcsicmp(path.begin()->c_str(), wide(own).c_str())) return {};
        files.push_back({line.substr(0, 64), path});
    }
    return files;
}

// Is what the list names there, unchanged, and nothing else?
static bool complete(const fs::path& folder) {
    const std::vector<Listed> files = list_of(folder);
    for (const Listed& x : files)
        if (sha256_of(folder / x.name) != x.sum) return false;
    size_t there = 0;
    std::error_code e;
    for (fs::recursive_directory_iterator i(folder, e), end; !e && i != end; i.increment(e))
        there += i->is_regular_file(e);
    return !e && !files.empty() && there == files.size() + 1; // and the list itself
}

bool is_package(const fs::path& folder) {
    std::error_code e;
    return fs::is_regular_file(in(folder, "tridrake.exe"), e) && !list_of(folder).empty();
}

// folders of the package in which nothing is left
static void remove_empty_folders(const fs::path& folder, const std::vector<Listed>& files) {
    std::error_code e;
    for (const Listed& x : files)
        for (fs::path p = x.name.parent_path(); !p.empty(); p = p.parent_path())
            if (!fs::remove(folder / p, e)) break; // only empty ones
}

bool runs_elsewhere(const fs::path& folder) {
    const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (all == INVALID_HANDLE_VALUE) return true;
    bool found = false;
    PROCESSENTRY32W p{};
    p.dwSize = sizeof p;
    for (BOOL more = Process32FirstW(all, &p); more && !found; more = Process32NextW(all, &p)) {
        if (p.th32ProcessID == GetCurrentProcessId() || _wcsicmp(p.szExeFile, L"tridrake.exe")) continue;
        const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, p.th32ProcessID);
        wchar_t path[MAX_PATH * 4];
        DWORD n = (DWORD) std::size(path);
        std::error_code e;
        // one that says nothing about itself may be from here
        found = !h || !QueryFullProcessImageNameW(h, 0, path, &n) ||
                fs::equivalent(fs::path(path).parent_path(), folder, e);
        if (h) CloseHandle(h);
    }
    CloseHandle(all);
    return found;
}

std::string skipped(const fs::path& folder) {
    std::ifstream f(in(folder, SKIPPED));
    std::string version;
    f >> version;
    return version;
}

void skip(const fs::path& folder, const std::string& version) {
    std::ofstream(in(folder, SKIPPED)) << version << "\n";
}

// A virus scanner may hold a file that is new for a moment.
static bool move(const fs::path& from, const fs::path& to) {
    for (int tries = 0;; ++tries) {
        if (MoveFileExW(from.c_str(), to.c_str(), 0)) return true;
        if (tries == 10) return false;
        Sleep(100);
    }
}

// the old version of the last update, except what the user has changed in it
static void forget_previous(const fs::path& folder) {
    std::error_code e;
    const fs::path old = in(folder, PREVIOUS);
    const std::vector<Listed> files = list_of(old);
    if (files.empty()) return;
    bool all = true;
    for (const Listed& x : files)
        if (fs::exists(old / x.name, e)) all &= sha256_of(old / x.name) == x.sum && fs::remove(old / x.name, e);
    remove_empty_folders(old, files);
    if (!all) return; // tridrake.exe may still run from there: next time
    fs::remove(in(old, LIST), e);
    fs::remove(old, e);
}

std::string change_places(const fs::path& from, const fs::path& to) {
    std::error_code e;
    const fs::path old = in(to, PREVIOUS);
    std::vector<Listed> theirs = list_of(from), ours = list_of(to);
    if (theirs.empty() || ours.empty()) return "a package has no list of its files";
    theirs.push_back({"", wide(LIST)});
    ours.push_back({"", wide(LIST)});
    forget_previous(to);    // from an update before, if its version never worked
    if (fs::exists(old, e)) // files that the user has changed, or a folder of the user's own
        for (int k = 1; k < 100 && fs::exists(old, e); ++k)
            if (const fs::path aside = to / (L"changed-files-" + std::to_wstring(k)); !fs::exists(aside, e))
                move(old, aside);
    if (!fs::create_directory(old, e)) return "TriDrake may not write into its folder";
    std::vector<std::pair<fs::path, fs::path>> done;
    fs::path stuck;
    auto bring = [&](const fs::path& a, const fs::path& b, const fs::path& name) {
        std::error_code ignored;
        fs::create_directories((b / name).parent_path(), ignored);
        if (!move(a / name, b / name)) {
            stuck = name;
            return false;
        }
        done.emplace_back(a / name, b / name);
        return true;
    };
    bool good = true;
    for (const Listed& x : ours) good = good && (!fs::exists(to / x.name, e) || bring(to, old, x.name));
    // something of the user's with the name of a new file goes aside too
    for (const Listed& x : theirs) good = good && (!fs::exists(to / x.name, e) || bring(to, old, x.name));
    for (const Listed& x : theirs) good = good && bring(from, to, x.name);
    if (good) {
        remove_empty_folders(to, ours);
        return "";
    }
    bool back = true;
    for (auto i = done.rbegin(); i != done.rend(); ++i) {
        fs::create_directories(i->first.parent_path(), e);
        back &= move(i->second, i->first);
    }
    remove_empty_folders(to, theirs);
    remove_empty_folders(old, ours);
    fs::remove(old, e);
    return utf8(stuck.wstring()) + " is in use or must not be changed" +
           (back ? "" : ". Not everything could be put back: the old files are in " + utf8(old.wstring()));
}

void clean_up(const fs::path& folder) {
    std::error_code e;
    fs::remove_all(in(folder, WORK), e);
    forget_previous(folder);
}

// ---- all of it

// runs a program in this folder without a window; its exit code, or -1
static int run(const fs::path& program, const std::wstring& options, const fs::path& folder, DWORD ms) {
    std::wstring line = L"\"" + program.wstring() + L"\" " + options;
    SECURITY_ATTRIBUTES given{sizeof given, nullptr, TRUE};
    const HANDLE nothing = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &given,
                                       OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW start{};
    start.cb = sizeof start;
    start.dwFlags = STARTF_USESTDHANDLES;
    start.hStdInput = start.hStdOutput = start.hStdError = nothing;
    PROCESS_INFORMATION p{};
    DWORD code = DWORD(-1);
    if (CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, folder.c_str(),
                       &start, &p)) {
        if (WaitForSingleObject(p.hProcess, ms) == WAIT_OBJECT_0)
            GetExitCodeProcess(p.hProcess, &code);
        else
            TerminateProcess(p.hProcess, 1); // tar or --help: nothing that holds the NPU
        CloseHandle(p.hThread);
        CloseHandle(p.hProcess);
    }
    CloseHandle(nothing);
    return (int) code;
}

static std::string install_from(const std::string& version, const fs::path& folder, const fs::path& work) {
    const std::string name = "tridrake-" + version + "-windows-arm64",
                      address = releases() + "/download/v" + version + "/" + name + ".zip";
    std::string package, sum;
    if (request(address + ".sha256", 20000, 1000, &sum, nullptr) != 200 ||
        request(address, 20000, size_t(200) << 20, &package, nullptr) != 200)
        return "the download did not work";
    sum = sum.substr(0, 64);
    std::transform(sum.begin(), sum.end(), sum.begin(), [](unsigned char c) { return (char) tolower(c); });
    if (sum.size() != 64 || sha256(package) != sum) return "the download is damaged: its checksum is wrong";
    {
        std::ofstream f(work / L"package.zip", std::ios::binary);
        f.write(package.data(), (std::streamsize) package.size());
        if (!f.flush()) return "there is no room for the download";
    }
    wchar_t system[MAX_PATH];
    GetSystemDirectoryW(system, MAX_PATH);
    const fs::path fresh = work / wide(name);
    if (run(fs::path(system) / L"tar.exe", L"-xf package.zip", work, 120000) || !complete(fresh))
        return "the package cannot be unpacked, or something is missing in it";
    if (run(fresh / L"tridrake.exe", L"--help", fresh, 30000)) return "the new version does not start on this computer";
    if (runs_elsewhere(folder)) return "another TriDrake is running from this folder, or still giving back its memory";
    return change_places(fresh, folder);
}

std::string install(const std::string& version, const fs::path& folder) {
    if (!newer(version, "0.0.0")) return "this is no version";
    if (!is_package(folder)) return "this TriDrake does not come from a package";
    if (runs_elsewhere(folder)) return "another TriDrake is running from this folder, or still giving back its memory";
    std::error_code e;
    const fs::path work = in(folder, WORK);
    fs::remove_all(work, e);
    if (!fs::create_directory(work, e)) return "TriDrake may not write into its folder";
    const std::string problem = install_from(version, folder, work);
    fs::remove_all(work, e);
    if (problem.empty()) fs::remove(in(folder, SKIPPED), e);
    return problem;
}

} // namespace tridrake::update
