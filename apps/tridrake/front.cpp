#include "front.h"
#include "base/options.h"
#include "base/utf8.h"
#include "base/wide.h"
#include "base/windows.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace tridrake {
namespace {

constexpr wchar_t PASSED[] = L"TRIDRAKE_BEHIND"; // the handles, for the second process
constexpr wchar_t NO_NPU[] = L"TRIDRAKE_NO_NPU"; // it has failed before
constexpr wchar_t HOLDS[] = L"Local\\TriDrake holds the NPU", ENDS[] = L"Local\\TriDrake gives back the NPU";

// what both processes have
struct Shared {
    HANDLE front = nullptr;                  // the first process
    HANDLE stop = nullptr, end = nullptr;    // Ctrl+C, Ctrl+Break
    HANDLE line = nullptr;                   // the second one wants a line
    HANDLE done = nullptr, result = nullptr; // everything is said; [1] in shared memory
    static constexpr int COUNT = 6;

    HANDLE* all() { return &front; }
};

Shared shared;
int windows = 0; // bit k: descriptor k is the window

bool is_window(HANDLE h) {
    DWORD mode;
    return h && h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode);
}

// ---- the first process

BOOL WINAPI pass_on(DWORD event) {
    if (event == CTRL_C_EVENT) return SetEvent(shared.stop);
    if (event == CTRL_BREAK_EVENT) return SetEvent(shared.end);
    return FALSE; // this process ends, and the other one notices
}

// The second process marks places in its text for the window. So what they ask for happens when everything before them stands there.
constexpr char LINE_WANTED = 5, ALL_SAID = 4;

HANDLE pipes[3] = {}; // this end of the pipes to and from the other process, if there are any
HANDLE all_shown = nullptr;
std::atomic<bool> asked{false}; // for a line: a conversation has begun

void put(HANDLE window, const std::wstring& w) {
    for (size_t at = 0; at < w.size();) {
        DWORD written = 0;
        const DWORD n = (DWORD) std::min<size_t>(w.size() - at, 8000);
        if (!WriteConsoleW(window, w.data() + at, n, &written, nullptr) || !written) return;
        at += written;
    }
}

// from the pipe to the window; a character is held back until all of its bytes are there
void show(HANDLE from, HANDLE window) {
    std::string held;
    char some[4096];
    for (DWORD n; ReadFile(from, some, sizeof some, &n, nullptr) && n;) {
        for (DWORD at = 0; at < n;) {
            const char* const mark =
                std::find_if(some + at, some + n, [](char c) { return c == LINE_WANTED || c == ALL_SAID; });
            held.append(some + at, size_t(mark - (some + at)));
            const size_t whole = whole_characters(held);
            put(window, wide(std::string_view(held).substr(0, whole)));
            held.erase(0, whole);
            at = DWORD(mark - some);
            if (at < n) SetEvent(some[at++] == LINE_WANTED ? shared.line : all_shown);
        }
    }
    SetEvent(all_shown);
}

// lines from the keyboard, only when the other process asks: what is typed before that must not appear in the middle of an answer
void type(HANDLE keyboard, HANDLE to, HANDLE wanted) {
    while (WaitForSingleObject(wanted, INFINITE) == WAIT_OBJECT_0) {
        asked = true;
        std::wstring line;
        wchar_t w[1024];
        DWORD n = 0;
        do {
            if (!ReadConsoleW(keyboard, w, 1024, &n, nullptr) || !n) {
                line = L"\x1a\n"; // Ctrl+C or the end
                break;
            }
            line.append(w, n);
        } while (line.back() != L'\n');
        const std::string text = utf8(line);
        if (!WriteFile(to, text.data(), (DWORD) text.size(), &n, nullptr)) return;
    }
}

HANDLE inheritable(HANDLE h) {
    HANDLE copy = nullptr;
    if (h && h != INVALID_HANDLE_VALUE)
        DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &copy, 0, TRUE, DUPLICATE_SAME_ACCESS);
    if (copy) return copy;
    SECURITY_ATTRIBUTES yes = {sizeof yes, nullptr, TRUE};
    return CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &yes, OPEN_EXISTING, 0,
                       nullptr);
}

} // namespace

int stay_in_front(bool npu) {
    SECURITY_ATTRIBUTES yes = {sizeof yes, nullptr, TRUE};
    DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &shared.front, SYNCHRONIZE, TRUE, 0);
    for (HANDLE* e : {&shared.stop, &shared.end, &shared.line}) *e = CreateEventW(&yes, FALSE, FALSE, nullptr);
    shared.done = CreateEventW(&yes, TRUE, FALSE, nullptr);
    all_shown = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    shared.result = CreateFileMappingW(INVALID_HANDLE_VALUE, &yes, PAGE_READWRITE, 0, sizeof(int), nullptr);
    for (int k = 0; k < Shared::COUNT; ++k)
        if (!shared.all()[k]) return -1;

    // The window's texts go through pipes, files and other programs' pipes are passed on as they are. One pipe for both outputs keeps their order.
    const HANDLE mine[3] = {GetStdHandle(STD_INPUT_HANDLE), GetStdHandle(STD_OUTPUT_HANDLE),
                            GetStdHandle(STD_ERROR_HANDLE)};
    HANDLE theirs[3] = {};
    for (int k = 0; k < 3; ++k) {
        if (!is_window(mine[k])) {
            theirs[k] = inheritable(mine[k]);
            continue;
        }
        windows |= 1 << k;
        if (k == 2 && windows & 2) {
            theirs[2] = theirs[1];
            continue;
        }
        HANDLE read, write;
        if (!CreatePipe(&read, &write, nullptr, 0)) return -1;
        theirs[k] = k ? write : read;
        pipes[k] = k ? read : write;
        SetHandleInformation(theirs[k], HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    }

    std::wstring passed = std::to_wstring(windows);
    for (int k = 0; k < Shared::COUNT; ++k) passed += L"," + std::to_wstring((uintptr_t) shared.all()[k]);
    SetEnvironmentVariableW(PASSED, passed.c_str());

    // it gets these handles and no others
    std::vector<HANDLE> handles(shared.all(), shared.all() + Shared::COUNT);
    for (int k = 0; k < 3; ++k)
        if (k != 2 || theirs[2] != theirs[1]) handles.push_back(theirs[k]);
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<uint8_t> room(size);
    STARTUPINFOEXW start = {};
    start.StartupInfo.cb = sizeof start;
    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    start.StartupInfo.hStdInput = theirs[0];
    start.StartupInfo.hStdOutput = theirs[1];
    start.StartupInfo.hStdError = theirs[2];
    start.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST) room.data();
    if (!InitializeProcThreadAttributeList(start.lpAttributeList, 1, 0, &size) ||
        !UpdateProcThreadAttribute(start.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                   handles.size() * sizeof(HANDLE), nullptr, nullptr))
        return -1;
    SetConsoleCtrlHandler(pass_on, TRUE);
    wchar_t self[MAX_PATH * 4];
    GetModuleFileNameW(nullptr, self, (DWORD) std::size(self));
    std::wstring line = GetCommandLineW();
    PROCESS_INFORMATION other = {};
    // Some programs end everything they have started together with themselves. This one leaves such a group, if it may.
    BOOL started = FALSE;
    const bool may_start = !env_int("TRIDRAKE_TEST_NO_SECOND", 0);
    for (DWORD leave : {CREATE_BREAKAWAY_FROM_JOB, 0})
        if (!started && may_start)
            started = CreateProcessW(self, line.data(), nullptr, nullptr, TRUE,
                                     CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | leave, nullptr, nullptr,
                                     &start.StartupInfo, &other);
    SetEnvironmentVariableW(PASSED, nullptr);
    if (!started) {
        SetConsoleCtrlHandler(pass_on, FALSE);
        return -1;
    }
    for (int k = 0; k < 3; ++k)
        if (k != 2 || theirs[2] != theirs[1]) CloseHandle(theirs[k]); // so that a pipe ends when the other process does
    std::vector<std::thread> shows;
    for (int k : {1, 2})
        if (pipes[k]) shows.emplace_back(show, pipes[k], mine[k]);
    if (pipes[0]) std::thread(type, mine[0], pipes[0], shared.line).detach();

    // Another program that has started this one may rely on the memory being free afterwards. Somebody at a window need not wait for that.
    const bool window = windows & 6;
    const HANDLE until[] = {other.hProcess, shared.done};
    int result = 1;
    if (WaitForMultipleObjects(window ? 2 : 1, until, FALSE, INFINITE) == WAIT_OBJECT_0 + 1) {
        if (const auto* r = (const int*) MapViewOfFile(shared.result, FILE_MAP_READ, 0, 0, 0)) result = *r;
        WaitForSingleObject(all_shown, 5000);
        for (auto& t : shows) t.detach(); // they still wait for more
        return result;
    }
    DWORD code = 1;
    GetExitCodeProcess(other.hProcess, &code);
    for (auto& s : shows) s.join();
    if (code >= 0x80000000) { // a stuck NPU makes its library end the program
        const bool again = npu && !asked && !GetEnvironmentVariableW(NO_NPU, nullptr, 0);
        fprintf(stderr, "\nTriDrake ended with the error %08lx%s\n", code,
                again ? ". Trying it without the NPU"
                : npu ? ". If it happens again, --gpu goes without the NPU"
                      : "");
        if (again) {
            SetEnvironmentVariableW(NO_NPU, L"1");
            shared = {};
            windows = 0;
            std::fill(std::begin(pipes), std::end(pipes), nullptr);
            return stay_in_front(npu);
        }
    }
    return (int) (code & 0x7fffffff);
}

// ---- the second process

namespace behind {

static HANDLE ending = nullptr, holding = nullptr;

bool here() {
    static const bool yes = [] {
        wchar_t text[256];
        const DWORD n = GetEnvironmentVariableW(PASSED, text, (DWORD) std::size(text));
        if (!n || n >= std::size(text)) return false;
        SetEnvironmentVariableW(PASSED, nullptr);
        wchar_t* p = text;
        windows = (int) wcstol(p, &p, 10);
        for (int k = 0; k < Shared::COUNT; ++k) {
            if (*p++ != L',') return false;
            shared.all()[k] = (HANDLE) (uintptr_t) wcstoull(p, &p, 10);
        }
        if (windows & 2) setvbuf(stdout, nullptr, _IONBF, 0); // as to a window
        // Windows slows down programs without a window, unless they say that they mind
        PROCESS_POWER_THROTTLING_STATE t = {};
        t.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &t, sizeof t);
        return true;
    }();
    return yes;
}

// Signing out and shutting down ask only programs with a window, so there is one that nobody sees.
static void (*tell)(unsigned long) = nullptr;

static LRESULT CALLBACK hear(HWND w, UINT message, WPARAM a, LPARAM b) {
    if (message != WM_QUERYENDSESSION) return DefWindowProcW(w, message, a, b);
    ShutdownBlockReasonCreate(w, L"TriDrake is giving back the memory of the NPU. This takes up to a minute.");
    tell(CTRL_CLOSE_EVENT);
    return FALSE;
}

void listen(void (*on_event)(unsigned long)) {
    if (!here()) return;
    tell = on_event;
    std::thread([on_event] {
        const HANDLE all[] = {shared.front, shared.stop, shared.end};
        for (;;) switch (WaitForMultipleObjects(3, all, FALSE, INFINITE)) {
            case WAIT_OBJECT_0 + 1:
                on_event(CTRL_C_EVENT);
                break;
            case WAIT_OBJECT_0 + 2:
                on_event(CTRL_BREAK_EVENT);
                break;
            default:
                return on_event(CTRL_CLOSE_EVENT);
            }
    }).detach();
    std::thread([] {
        WNDCLASSW c = {};
        c.lpfnWndProc = hear;
        c.lpszClassName = L"TriDrake";
        c.hInstance = GetModuleHandleW(nullptr);
        RegisterClassW(&c);
        if (!CreateWindowW(c.lpszClassName, L"TriDrake", 0, 0, 0, 0, 0, nullptr, nullptr, c.hInstance, nullptr)) return;
        for (MSG m; GetMessageW(&m, nullptr, 0, 0) > 0;) DispatchMessageW(&m);
    }).detach();
}

bool window(int descriptor) {
    return here() && windows >> descriptor & 1;
}

// where texts for the window go, or nullptr
static FILE* to_window() {
    return window(1) ? stdout : window(2) ? stderr : nullptr;
}

void ask_for_line() {
    if (!window(0)) return;
    if (FILE* f = to_window()) {
        fputc(LINE_WANTED, f);
        fflush(f);
    } else
        SetEvent(shared.line);
}

void wait_for_the_last_one() {
    if (!here()) return;
    holding = CreateMutexW(nullptr, FALSE, HOLDS);
    if (holding && WaitForSingleObject(holding, 0) == WAIT_TIMEOUT)
        if (const HANDLE e = OpenEventW(SYNCHRONIZE, FALSE, ENDS)) {
            if (WaitForSingleObject(e, 0) == WAIT_OBJECT_0) {
                CloseHandle(e); // it must be gone when this process makes its own
                fputs("the last TriDrake is still giving back the memory of the NPU; waiting for it\n", stderr);
                if (WaitForSingleObject(holding, 180000) != WAIT_TIMEOUT)
                    ending = CreateEventW(nullptr, TRUE, FALSE, ENDS);
            } else
                CloseHandle(e); // another one is at work
            return;
        }
    ending = CreateEventW(nullptr, TRUE, FALSE, ENDS);
}

void done(int result) {
    if (!here()) return;
    fflush(stdout);
    if (FILE* f = to_window()) fputc(ALL_SAID, f);
    fflush(stderr);
    if (auto* r = (int*) MapViewOfFile(shared.result, FILE_MAP_WRITE, 0, 0, 0)) *r = result;
    if (ending) SetEvent(ending);
    SetEvent(shared.done);
}

} // namespace behind
} // namespace tridrake
