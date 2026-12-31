// The chat page that the server shows to people: the files of src/serve/page and PDF.js, which are part of the program
#pragma once
#include <string>
#include <string_view>

namespace tridrake {

struct PageFile {
    const char *path, *type;
    std::string_view text;
};

const PageFile* page_file(const std::string& path); // nullptr: there is none

} // namespace tridrake
