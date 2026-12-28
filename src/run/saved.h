// A conversation on the SSD: everything the engine and the drafter know about the text so far. Loading it replaces reading the text again,
// and going on afterwards gives bit for bit what going on without the detour would have given.
//
// About 11.5 KB per token and 150 to 170 MB on top. A file fits only the weights it was made with.
#pragma once
#include "draft/drafter.h"
#include <string>

namespace tridrake {

// Both return an empty string, or what went wrong. d may be nullptr.
// Saving does not change the conversation. If saving fails, an older file of that name stays as it was.
std::string save_conversation(const std::string& path, Engine& e, Drafter* d);

// After an error the engine still holds the conversation it had. Only if the disk fails in the middle of the state, it holds an empty one:
// there is no room for two. What comes next must be at least one token: the last scores are not in the file.
std::string load_conversation(const std::string& path, Engine& e, Drafter* d);

// Which weights these are, whatever the file is called. 0: the file cannot be read. Takes a fraction of a second.
uint64_t fingerprint(const Model& m);

} // namespace tridrake
