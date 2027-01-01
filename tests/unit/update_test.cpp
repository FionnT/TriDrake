#include "run/update.h"
#include "base/wide.h"
#include "test.h"
#include <bcrypt.h>
#include <fstream>
#include <map>
#include <sstream>

using namespace tridrake;
namespace fs = std::filesystem;
using Files = std::map<std::string, std::string>;

static std::string read(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static void write(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << text;
}

static std::string sum(const std::string& data) {
    uint8_t b[32];
    BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, (PUCHAR) data.data(), (ULONG) data.size(), b, 32);
    std::string s;
    char two[3];
    for (uint8_t x : b) snprintf(two, 3, "%02x", x), s += two;
    return s;
}

// a package with these files and their list
static void package(const fs::path& folder, const Files& files) {
    std::string list;
    for (const auto& [name, text] : files) {
        write(folder / wide(name), text);
        list += sum(text) + "  " + name + "\n";
    }
    write(folder / update::LIST, list);
}

// everything in the folder except the lists
static Files all(const fs::path& folder) {
    Files files;
    for (const auto& x : fs::recursive_directory_iterator(folder)) {
        const std::string name = utf8(fs::relative(x.path(), folder).generic_wstring());
        if (x.is_directory())
            files[name + "/"] = "";
        else if (x.path().filename() != update::LIST)
            files[name] = read(x.path());
    }
    return files;
}

struct Folder {
    fs::path at = fs::temp_directory_path() /
                  (L"tridrake-\u00fcpdate-" + std::to_wstring(GetCurrentProcessId())); // not only English letters

    Folder() {
        fs::remove_all(at);
        fs::create_directories(at);
    }

    ~Folder() {
        std::error_code e;
        fs::remove_all(at, e);
    }
};

static const Files OLD = {{"tridrake.exe", "old program"},
                          {"old.dll", "old library"},
                          {"docs/A.md", "old text"},
                          {"gone/B.md", "old"}},
                   NEW = {{"tridrake.exe", "new program"},
                          {"new.dll", "new library"},
                          {"docs/A.md", "new text"},
                          {"more/deep/C.md", "new"}},
                   MINE = {{"models/m.gguf", "a model"},
                           {"tridrake.json", "{}"},
                           {"docs/mine.txt", "a note"},
                           {"chat.txt", "mine"}};

TEST(only_a_finished_later_version_is_newer) {
    CHECK(update::newer("0.3.1", "0.3.0") && update::newer("v0.4.0", "0.3.9") && update::newer("0.3.10", "0.3.9") &&
          update::newer("1.0.0", "0.99.99"));
    CHECK(!update::newer("0.3.0", "0.3.0") && !update::newer("0.2.9", "0.3.0"));
    CHECK(update::newer("0.4.0", "0.4.0-beta.1") && !update::newer("0.4.0-beta.2", "0.4.0-beta.1"));
    for (const char* no : {"", "v", "0.4", "0.4.0x", "-1.0.0", "0.-4.0", "../../0.9.9", "0.9.9/../x", " 9.9.9"})
        CHECK(!update::newer(no, "0.3.0"));
}

TEST(an_update_leaves_nothing_old_and_nothing_of_the_user_changes) {
    Folder f;
    const fs::path here = f.at / "TriDrake", fresh = here / "tridrake-update" / "new";
    package(here, OLD);
    for (const auto& [name, text] : MINE) write(here / name, text);
    package(fresh, NEW);
    CHECK(update::is_package(here));
    CHECK(update::change_places(fresh, here).empty());
    update::clean_up(here); // as after the first good start
    Files want = {{"docs/", ""}, {"more/", ""}, {"more/deep/", ""}, {"models/", ""}};
    want.insert(NEW.begin(), NEW.end());
    want.insert(MINE.begin(), MINE.end());
    CHECK(all(here) == want);
    CHECK(update::is_package(here));
}

TEST(until_the_new_version_works_the_old_one_is_kept) {
    Folder f;
    package(f.at / "a", OLD);
    package(f.at / "b", NEW);
    CHECK(update::change_places(f.at / "b", f.at / "a").empty());
    Files kept = all(f.at / "a" / update::PREVIOUS);
    CHECK(kept.erase("docs/") && kept.erase("gone/") && kept == OLD);
    CHECK(update::is_package(f.at / "a" / update::PREVIOUS));
}

TEST(what_the_user_has_changed_in_the_package_is_not_deleted) {
    Folder f;
    const fs::path here = f.at / "a";
    package(here, OLD);
    write(here / "docs/A.md", "my notes in it");
    write(here / "new.dll", "mine, with a name that the new version needs");
    package(f.at / "b", NEW);
    CHECK(update::change_places(f.at / "b", here).empty());
    update::clean_up(here);
    CHECK(read(here / "docs/A.md") == "new text" && read(here / "new.dll") == "new library");
    CHECK(read(here / update::PREVIOUS / "docs/A.md") == "my notes in it");
    CHECK(read(here / update::PREVIOUS / "new.dll") == "mine, with a name that the new version needs");
    CHECK(!fs::exists(here / update::PREVIOUS / "old.dll") && !fs::exists(here / update::PREVIOUS / "gone"));
    // and the next update does not mind
    package(f.at / "c", OLD);
    CHECK(update::change_places(f.at / "c", here).empty());
    CHECK(read(here / "changed-files-1/docs/A.md") == "my notes in it" && read(here / "tridrake.exe") == "old program");
}

TEST(an_update_that_fails_puts_everything_back) {
    for (const char* held : {"tridrake.exe", "docs/A.md", "old.dll"}) {
        Folder f;
        const fs::path here = f.at / "a";
        package(here, OLD);
        for (const auto& [name, text] : MINE) write(here / name, text);
        package(f.at / "b", NEW);
        const Files before = all(here), theirs = all(f.at / "b");
        // as a program that has the file open and lets nobody rename it
        const HANDLE h =
            CreateFileW((here / held).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        const std::string problem = update::change_places(f.at / "b", here);
        CloseHandle(h);
        CHECK(problem.find("in use") != std::string::npos && problem.find("Not everything") == std::string::npos);
        CHECK(all(here) == before && all(f.at / "b") == theirs && update::is_package(here));
    }
}

TEST(a_list_that_leads_out_of_the_package_is_refused) {
    for (const char* bad : {"../x.dll", "a/../../x.dll", "C:/x.dll", "/x.dll", "a\\..\\x.dll", "models/m.gguf",
                            "Models/m.gguf", "tridrake.json", "previous-version/x", "tridrake-update/x", "a/./x"}) {
        Folder f;
        package(f.at, {{"tridrake.exe", "x"}});
        CHECK(update::is_package(f.at));
        std::ofstream(f.at / update::LIST, std::ios::app | std::ios::binary) << sum("x") << "  " << bad << "\n";
        CHECK(!update::is_package(f.at));
    }
    Folder f;
    package(f.at, OLD);
    write(f.at / update::LIST, "no list\n");
    CHECK(!update::is_package(f.at));
}

TEST(a_skipped_version_is_remembered) {
    Folder f;
    CHECK(update::skipped(f.at).empty());
    update::skip(f.at, "0.3.1");
    CHECK(update::skipped(f.at) == "0.3.1");
}
