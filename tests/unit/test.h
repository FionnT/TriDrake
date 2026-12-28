// A very small test framework: TEST(name) { CHECK(condition); }
#pragma once
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

namespace tridrake::test {

struct Case {
    const char* name;
    std::function<void()> run;
};

std::vector<Case>& cases();
extern int failures;

struct Add {
    Add(const char* name, std::function<void()> f) { cases().push_back({name, std::move(f)}); }
};

} // namespace tridrake::test

#define TEST(name)                                                                                                     \
    static void test_##name();                                                                                         \
    static const tridrake::test::Add add_##name(#name, test_##name);                                                   \
    static void test_##name()

#define CHECK(...)                                                                                                     \
    do {                                                                                                               \
        if (!(__VA_ARGS__)) {                                                                                          \
            ++tridrake::test::failures;                                                                                \
            printf("  %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);                                                 \
        }                                                                                                              \
    } while (0)
