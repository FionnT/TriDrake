// tridrake-tests [part of a name]: unit tests that need no model and take a few seconds
#include "ggml.h"
#include "test.h"
#include <cstring>

namespace tridrake::test {

std::vector<Case>& cases() {
    static std::vector<Case> all;
    return all;
}

int failures = 0;

} // namespace tridrake::test

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); // after a crash the last line shows where
    // some tests open files that are missing or damaged on purpose; what ggml says about it would look like a problem
    ggml_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    int run = 0, bad = 0;
    for (const auto& c : tridrake::test::cases()) {
        if (argc > 1 && !strstr(c.name, argv[1])) continue;
        tridrake::test::failures = 0;
        c.run();
        ++run;
        if (tridrake::test::failures) ++bad;
        printf("%s %s\n", tridrake::test::failures ? "FAILED" : "ok    ", c.name);
    }
    printf("%d tests, %d failed\n", run, bad);
    return bad || !run ? 1 : 0;
}
