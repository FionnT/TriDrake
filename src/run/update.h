// A newer version of TriDrake, from its releases on GitHub, in the place of this one.
//
// Only an unpacked package is ever changed, never a build from source, and nothing happens without a yes. Every package has a list of its files with their
// checksums. An update takes away what the old list names and brings what the new one names: nothing of the old version stays, and models, settings
// and whatever else the user has there are left alone. The new version is unpacked beside the old one first, compared with its list, and has to start.
// The old files wait in the folder previous-version until the new version has loaded the model once. Windows lets a running program rename its own
// files, so nobody else is needed for that.
//
// The checksum of the package comes from the same place as the package: it finds a damaged download, not a wrong one. The connection is encrypted, and
// Windows checks whom it goes to.
#pragma once
#include <filesystem>
#include <string>

namespace tridrake {

namespace update {

inline constexpr const char* PREVIOUS = "previous-version";
inline constexpr const char* LIST = "package-files.txt"; // lines as sha256sum writes them; scripts/release.ps1 makes it

// Is `theirs`, such as 0.3.1 or v0.3.1, a finished version after `ours`? Of 0.4.0-beta.1 and 0.4.0 the second is the newer one.
bool newer(const std::string& theirs, const std::string& ours);

// Is this the folder of an unpacked package, which an update may change?
bool is_package(const std::filesystem::path& folder);

// The number of the latest release, without "v". Empty: nobody has answered in this time, or not as expected. Sends nothing but the question.
std::string latest(int ms);

std::string page(const std::string& version); // where its changes are described

// Does another TriDrake run from this folder, or is one still giving back its memory?
bool runs_elsewhere(const std::filesystem::path& folder);

// Downloads this version, checks it and puts it into the folder. Returns why that did not work, or an empty string. Then everything is as before.
std::string install(const std::string& version, const std::filesystem::path& folder);

// Part of it: the package in the folder `from` takes the place of the one in `to`, whose files go to to/previous-version. All or nothing.
std::string change_places(const std::filesystem::path& from, const std::filesystem::path& to);

// Once the new version works: deletes what the last update has left. A file of the old package that the user has changed stays in previous-version,
// and the next update calls that folder changed-files-1.
void clean_up(const std::filesystem::path& folder);

// The version that the user does not want to be asked about again
std::string skipped(const std::filesystem::path& folder);
void skip(const std::filesystem::path& folder, const std::string& version);

} // namespace update

} // namespace tridrake
