// Options from the environment, for experiments. The apps' own options are on their command lines.
#pragma once
#include <cstdlib>
#include <string>

namespace tridrake {

inline std::string env(const char* name, const char* fallback) {
    const char* v = getenv(name);
    return v && *v ? v : fallback;
}

inline int env_int(const char* name, int fallback) {
    const char* v = getenv(name);
    return v && *v ? atoi(v) : fallback;
}

// The lookahead experiment always uses blocking CPU waits.
inline bool pipeline_requested() {
    return env_int("TRIDRAKE_HYBRID", 0) == 1 && env_int("TRIDRAKE_PIPELINE", 0) == 1;
}

} // namespace tridrake
