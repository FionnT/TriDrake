#include "serve/page.h"
#include "serve/page_files.h" // made by CMake

namespace tridrake {

const PageFile* page_file(const std::string& path) {
    static const PageFile FILES[] = {{"/", "text/html; charset=utf-8", INDEX_HTML},
                                     {"/page.css", "text/css; charset=utf-8", PAGE_CSS},
                                     {"/page.js", "text/javascript; charset=utf-8", PAGE_JS},
                                     {"/markdown.js", "text/javascript; charset=utf-8", MARKDOWN_JS},
                                     {"/icon.svg", "image/svg+xml", ICON_SVG},
                                     {"/favicon.ico", "image/svg+xml", ICON_SVG}}; // some browsers ask for it anyway
    for (auto& f : FILES)
        if (path == f.path) return &f;
    return nullptr;
}

} // namespace tridrake
