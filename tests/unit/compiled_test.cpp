// Compiled GPU programs kept in a file (gpu/compiled.h)
#include "gpu/compiled.h"
#include "base/windows.h"
#include "test.h"
#include <filesystem>
#include <fstream>

using namespace tridrake;
namespace fs = std::filesystem;

namespace {

// an empty folder that goes away again
struct Folder {
    fs::path path = fs::temp_directory_path() / ("tridrake-compiled-" + std::to_string(GetCurrentProcessId()));
    Folder() {
        std::error_code e;
        fs::remove_all(path, e);
    }
    ~Folder() {
        std::error_code e;
        fs::remove_all(path, e);
    }
    std::vector<fs::path> files() const {
        std::vector<fs::path> v;
        std::error_code e;
        for (const auto& f : fs::directory_iterator(path, e)) v.push_back(f.path());
        return v;
    }
};

const Compiled::Programs SOME = {{1, 2, 3}, std::vector<uint8_t>(5000, 7), {9}};

} // namespace

TEST(compiled_programs_come_back_as_they_were) {
    const Folder folder;
    const Compiled c(folder.path.wstring(), "driver 1, text, options");
    CHECK(c.read(3).empty()); // not even the folder is there
    CHECK(c.write(SOME));
    CHECK(c.read(3) == SOME);
    CHECK(folder.files().size() == 1); // nothing half finished stays behind
    const Compiled::Programs others = {{4}, {5, 6}, {7}};
    CHECK(c.write(others) && c.read(3) == others);
}

TEST(compiled_programs_of_another_driver_or_text_are_not_used) {
    const Folder folder;
    const Compiled one(folder.path.wstring(), "driver 1"), two(folder.path.wstring(), "driver 2");
    CHECK(one.write(SOME));
    CHECK(two.read(3).empty());
    CHECK(one.read(2).empty() && one.read(4).empty()); // another number of programs
    // even if the file has the right name
    CHECK(two.write(SOME));
    const auto files = folder.files();
    CHECK(files.size() == 2);
    fs::copy_file(files[0], files[1], fs::copy_options::overwrite_existing);
    CHECK(one.read(3).empty() != two.read(3).empty());
}

TEST(damaged_files_of_compiled_programs_count_as_none) {
    const Folder folder;
    const Compiled c(folder.path.wstring(), "driver 1");
    CHECK(c.write(SOME));
    const fs::path file = folder.files()[0];
    const auto size = (size_t) fs::file_size(file);
    for (size_t at = 0; at < size; at += at < 80 ? 1 : 997) { // every byte of the head, and some of the programs
        CHECK(c.write(SOME));
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg((std::streamoff) at);
        const char was = (char) f.get();
        f.seekp((std::streamoff) at);
        f.put(char(was ^ 0x40));
        f.close();
        CHECK(c.read(3).empty());
    }
    for (size_t left : {size_t(0), size_t(10), size / 2, size - 1}) {
        CHECK(c.write(SOME));
        fs::resize_file(file, left);
        CHECK(c.read(3).empty());
    }
    CHECK(c.write(SOME) && c.read(3) == SOME);
}

TEST(without_a_folder_nothing_is_kept) {
    const Compiled c(L"", "driver 1");
    CHECK(!c.write(SOME));
    CHECK(c.read(3).empty());
    const Folder folder;
    fs::create_directories(folder.path);
    std::ofstream(folder.path / "file") << "x";
    const Compiled inside((folder.path / "file").wstring(), "driver 1"); // a file is in the way
    CHECK(!inside.write(SOME));
    CHECK(inside.read(3).empty());
}

TEST(only_the_latest_compiled_programs_stay) {
    const Folder folder;
    for (int i = 0; i < 9; ++i) CHECK(Compiled(folder.path.wstring(), "driver " + std::to_string(i)).write(SOME));
    CHECK(folder.files().size() == Compiled::KEPT);
    CHECK(Compiled(folder.path.wstring(), "driver 8").read(3) == SOME);
}
