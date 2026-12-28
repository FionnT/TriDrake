// tridrake.json, a file next to tridrake.exe with the same options as the command line, without the dashes:
//   { "model": "models/Qwen4-35B-A3B.gguf", "draft": "models/draft.gguf", "port": 8484, "mode": "quiet" }
// Paths in it start at its folder. What is said on the command line wins.
#pragma once
#include <string>
#include <vector>

namespace tridrake {

struct Settings {
    std::vector<std::string> options; // as if they stood on the command line
    std::string problem;              // why the file cannot be used; empty = it can
};

Settings read_settings(const std::string& text, const std::string& folder);

// The settings and then the command line, without settings that the command line contradicts: who reads, who writes. "--mode quiet" becomes
// "--write-gpu" and "--mode long-context" becomes "--write-cpu", their older names.
std::vector<std::string> with_command_line(const std::vector<std::string>& settings,
                                           const std::vector<std::string>& command_line);

// The mode if nobody has chosen one: quiet, where the GPU writes, or long-context, where the CPU does. The quiet one writes faster on average and takes
// less than half the power. It takes 1.2 to 1.5 times as long to read, because layers have to change hands before the GPU can write. Whoever wants a
// context longer than this waits minutes for that, and little memory is left. With few fast cores the CPU would write slowly.
constexpr int QUIET_UP_TO = 262144;

constexpr bool quiet_suits(int context, int fast_cores) {
    return context <= QUIET_UP_TO || fast_cores < 10;
}

} // namespace tridrake
