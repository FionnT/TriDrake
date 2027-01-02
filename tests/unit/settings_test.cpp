#include "run/settings.h"
#include "test.h"

using namespace tridrake;
using Options = std::vector<std::string>;

TEST(settings_are_options_without_dashes) {
    const Settings s = read_settings(
        R"({"model": "models/a.gguf", "draft": "D:/b.gguf", "port": 9000, "write-gpu": true, "quiet": false,
        "temp": 0.7, "effort": "low", "mmproj": null /* none */})",
        "C:\\TriDrake");
    CHECK(s.problem.empty());
    CHECK((s.options == Options{"--model", "C:\\TriDrake\\models\\a.gguf", "--draft", "D:/b.gguf", "--port", "9000",
                                "--write-gpu", "--temp", "0.7", "--effort", "low"}));
}

TEST(settings_with_a_mark_or_a_mistake) {
    CHECK(read_settings("\xef\xbb\xbf{}", ".").problem.empty());
    CHECK(!read_settings("", ".").problem.empty());
    CHECK(!read_settings(R"({"model": "C:\models\a.gguf"})", ".").problem.empty());
    CHECK(!read_settings(R"({"port": [1]})", ".").problem.empty());
}

TEST(the_quiet_mode_is_the_gpu_writing) {
    const Settings s = read_settings(R"({"mode": "quiet", "port": 9000})", ".");
    CHECK((with_command_line(s.options, {"Hello"}) == Options{"--write-gpu", "--port", "9000", "Hello"}));
    CHECK((with_command_line(s.options, {"--write-cpu"}) == Options{"--port", "9000", "--write-cpu"}));
    CHECK((with_command_line(s.options, {"--cpu"}) == Options{"--port", "9000", "--cpu"}));
    CHECK((with_command_line({"--cpu"}, {"--gpu", "--mode", "quiet"}) == Options{"--gpu", "--write-gpu"}));
    CHECK((with_command_line(s.options, {"--mode", "long-context"}) == Options{"--port", "9000", "--write-cpu"}));
    CHECK((with_command_line({}, {"--mode", "loud"}) ==
           Options{"--mode", "loud"})); // the program says that there is none
}

TEST(a_long_context_calls_for_the_long_context_mode) {
    CHECK(quiet_suits(32768, 12, 31.6, 20) && quiet_suits(131072, 12, 31.6, 20) && quiet_suits(262144, 12, 31.6, 20));
    CHECK(!quiet_suits(262145, 12, 31.6, 40) && !quiet_suits(524288, 12, 31.6, 40)); // 48 GB as Windows comes
    CHECK(quiet_suits(524288, 6, 31.6, 40));                                         // six fast cores write too slowly
}

TEST(with_enough_memory_the_quiet_mode_suits_every_context) {
    CHECK(quiet_suits(524288, 12, 38.1, 39.8));  // 48 GB with the raised limit, or 64 GB
    CHECK(!quiet_suits(524288, 12, 38.1, 32.9)); // other programs need too much
    CHECK(!quiet_suits(524288, 12, 25.3, 28));   // 32 GB with the raised limit
}

TEST(the_command_line_wins) {
    CHECK((with_command_line({"--gpu", "--port", "9000"}, {"--npu", "Hello"}) ==
           Options{"--port", "9000", "--npu", "Hello"}));
    CHECK((with_command_line({"--write-gpu"}, {"--write-cpu"}) == Options{"--write-cpu"}));
    CHECK((with_command_line({"--write-gpu"}, {"--cpu"}) == Options{"--cpu"}));
    CHECK((with_command_line({"--write-gpu", "--ctx", "8192"}, {"--ctx", "4096"}) ==
           Options{"--write-gpu", "--ctx", "8192", "--ctx", "4096"})); // the last one counts
}
