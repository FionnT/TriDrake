#include "serve/page.h"
#include "serve/page_files.h" // made by CMake
#include "serve/pdfjs_files.h" // this one too
#include <vector>

namespace tridrake {

const PageFile* page_file(const std::string& path) {
    static const PageFile FILES[] = {{"/", "text/html; charset=utf-8", INDEX_HTML},
                                     {"/page.css", "text/css; charset=utf-8", PAGE_CSS},
                                     {"/page.js", "text/javascript; charset=utf-8", PAGE_JS},
                                     {"/markdown.js", "text/javascript; charset=utf-8", MARKDOWN_JS},
                                     {"/documents.js", "text/javascript; charset=utf-8", DOCUMENTS_JS},
                                     {"/dragons.svg", "image/svg+xml", DRAGONS_SVG},
                                     {"/favicon.ico", "image/svg+xml", DRAGONS_SVG}}; // some browsers ask for it anyway
    for (auto& f : FILES)
        if (path == f.path) return &f;
    static const std::vector<PageFile> LIBRARY = [] {
        std::vector<PageFile> all;
        for (auto& f : PDFJS)
            all.push_back({f.path, std::string_view(f.path).ends_with(".mjs") ? "text/javascript; charset=utf-8" : "application/octet-stream", f.bytes});
        return all;
    }();
    for (auto& f : LIBRARY)
        if (path == f.path) return &f;
    return nullptr;
}

} // namespace tridrake
