// The GPU programs for writing, compiled, in a file of the user's profile. The driver compiles one at a time and takes 9 s for all of them, at every
// start; reading them takes 0.02 s.
//
// A file belongs to exactly one driver, one text of the programs and one set of options: all of that is in `about`. After a change there is simply no file
// yet. A damaged one counts as none. Nothing here is an error for the user: without a file the programs are compiled as before.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tridrake {

class Compiled {
public:
    using Programs = std::vector<std::vector<uint8_t>>;

    static constexpr size_t KEPT = 6; // files at most, about 4 MB each: the oldest ones go first

    // folder: empty = nothing is read or written
    Compiled(std::wstring folder, const std::string& about);

    // %LOCALAPPDATA%\TriDrake\gpu-programs, or the folder TRIDRAKE_PROGRAMS; empty if that is "0"
    static std::wstring usual_folder();

    Programs read(size_t count) const; // that many, or none
    bool write(const Programs& programs) const;

private:
    std::wstring folder, path;
    uint64_t about[2]; // two different sums
};

} // namespace tridrake
