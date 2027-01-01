#include "offer.h"
#include "base/options.h"
#include "base/utf8.h"
#include "base/wide.h"
#include "run/update.h"
#include <cstdio>

namespace tridrake {

static const wchar_t* const JUST_UPDATED =
    L"TRIDRAKE_UPDATED"; // for the new version that the old one starts: do not ask again

static std::filesystem::path own_file() {
    wchar_t self[MAX_PATH * 4];
    GetModuleFileNameW(nullptr, self, (DWORD) std::size(self));
    return self;
}

static bool at_window(DWORD which) {
    DWORD mode;
    return GetConsoleMode(GetStdHandle(which), &mode) || env_int("TRIDRAKE_TEST_ASK", 0);
}

// the first letter of the answer, small; 0: none
static char answer() {
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    std::string line;
    DWORD mode, n = 0;
    if (GetConsoleMode(in, &mode)) {
        FlushConsoleInputBuffer(in); // what was typed before the question is no answer
        wchar_t w[256];
        if (ReadConsoleW(in, w, 256, &n, nullptr)) line = utf8({w, n});
    } else
        for (char c; ReadFile(in, &c, 1, &n, nullptr) && n && c != '\n';) line += c;
    line = trimmed(line);
    return line.empty() ? '\0' : (char) tolower((unsigned char) line[0]);
}

static bool take(const std::string& version, const std::filesystem::path& folder) {
    fputs("updating ...\n", stderr);
    const std::string problem = update::install(version, folder);
    if (problem.empty())
        fprintf(stderr, "TriDrake %s is in place\n", version.c_str());
    else
        fprintf(stderr, "The update did not work: %s. TriDrake %s stays as it was\n", problem.c_str(),
                TRIDRAKE_VERSION);
    return problem.empty();
}

int update_now() {
    const auto folder = own_file().parent_path();
    if (!update::is_package(folder)) {
        fputs("This TriDrake does not come from a package that can update itself. The newest one is on "
              "https://github.com/kylezhu88/TriDrake/releases\n",
              stderr);
        return 1;
    }
    const std::string version = update::latest(15000);
    if (version.empty()) {
        fputs("GitHub does not answer. Please try again later\n", stderr);
        return 1;
    }
    if (!update::newer(version, TRIDRAKE_VERSION)) {
        fprintf(stderr, "TriDrake %s is the newest version\n", TRIDRAKE_VERSION);
        return 0;
    }
    fprintf(stderr,
            "TriDrake %s is out, this is %s. What is new: %s\n"
            "The download has about 8 MB. Models and settings stay as they are. Update now? [y/n] ",
            version.c_str(), TRIDRAKE_VERSION, update::page(version).c_str());
    if (answer() != 'y') {
        fputs("nothing was changed\n", stderr);
        return 0;
    }
    return take(version, folder) ? 0 : 1;
}

static BOOL WINAPI leave_it_to_the_other(DWORD) {
    return TRUE;
}

// the new version with the same command line, in the same window
static bool go_on(const std::filesystem::path& program, int& result) {
    SetEnvironmentVariableW(JUST_UPDATED, L"1");
    std::wstring line = GetCommandLineW();
    STARTUPINFOW start{};
    start.cb = sizeof start;
    PROCESS_INFORMATION p{};
    SetConsoleCtrlHandler(leave_it_to_the_other, TRUE);
    if (!CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &start, &p)) {
        fputs("Please start TriDrake again\n", stderr);
        result = 1;
        return true;
    }
    WaitForSingleObject(p.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(p.hProcess, &code);
    CloseHandle(p.hThread);
    CloseHandle(p.hProcess);
    result = (int) code;
    return true;
}

bool offer_update(int& result) {
    if (GetEnvironmentVariableW(JUST_UPDATED, nullptr, 0) || !at_window(STD_INPUT_HANDLE) ||
        !at_window(STD_ERROR_HANDLE))
        return false;
    const auto program = own_file(), folder = program.parent_path();
    if (!update::is_package(folder) || update::runs_elsewhere(folder)) return false;
    const std::string version = update::latest(1500);
    if (!update::newer(version, TRIDRAKE_VERSION) || version == update::skipped(folder)) return false;
    fprintf(stderr,
            "TriDrake %s is out, this is %s. What is new: %s\n"
            "The download has about 8 MB. Models and settings stay as they are.\n"
            "Update now? [y]es, [n]ot now, [s]kip this version: ",
            version.c_str(), TRIDRAKE_VERSION, update::page(version).c_str());
    const char said = answer();
    if (said == 's') update::skip(folder, version);
    return said == 'y' && take(version, folder) && go_on(program, result);
}

void update_works() {
    update::clean_up(own_file().parent_path());
}

} // namespace tridrake
