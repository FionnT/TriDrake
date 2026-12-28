#include "run/settings.h"
#include "base/wide.h"
#include <algorithm>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace tridrake {

static std::string from_folder(const std::string& folder, const std::string& path) {
    const std::filesystem::path p(wide(path));
    return p.is_absolute() ? path : utf8((std::filesystem::path(wide(folder)) / p).lexically_normal().wstring());
}

Settings read_settings(const std::string& text, const std::string& folder) {
    Settings s;
    const size_t begin = text.rfind("\xef\xbb\xbf", 0) == 0 ? 3 : 0; // Windows' editor may put a mark in front
    const auto j = nlohmann::ordered_json::parse(text.begin() + begin, text.end(), nullptr, false, true);
    if (!j.is_object()) {
        s.problem = "it is not JSON in curly brackets. Backslashes in paths must be doubled, or use /";
        return s;
    }
    for (const auto& [name, value] : j.items()) {
        const std::string option = "--" + name;
        if (value.is_boolean()) {
            if (value.get<bool>()) s.options.push_back(option);
        } else if (value.is_string() || value.is_number()) {
            const std::string v = value.is_string() ? value.get<std::string>() : value.dump();
            if (v.empty()) continue;
            const bool path = name == "model" || name == "draft" || name == "mmproj";
            s.options.insert(s.options.end(), {option, path ? from_folder(folder, v) : v});
        } else if (!value.is_null()) {
            s.problem = "\"" + name + "\" must be a text, a number, true or false";
            return s;
        }
    }
    return s;
}

// "--mode quiet" and "--write-gpu" are the same, "--mode long-context" and "--write-cpu" too, so only one of each has to be compared with the others.
static std::vector<std::string> modes_spelled_out(std::vector<std::string> all) {
    for (size_t i = 0; i + 1 < all.size(); ++i)
        if (all[i] == "--mode" && (all[i + 1] == "quiet" || all[i + 1] == "long-context")) {
            all[i] = all[i + 1] == "quiet" ? "--write-gpu" : "--write-cpu";
            all.erase(all.begin() + (std::ptrdiff_t) i + 1);
        }
    return all;
}

std::vector<std::string> with_command_line(const std::vector<std::string>& settings,
                                           const std::vector<std::string>& command_line) {
    static const std::vector<std::vector<std::string>> EITHER = {{"--both", "--npu", "--gpu", "--cpu"},
                                                                 {"--write-gpu", "--write-cpu"}};
    std::vector<std::string> all = modes_spelled_out(settings);
    const std::vector<std::string> line = modes_spelled_out(command_line);
    auto said = [&](const std::string& option) {
        return std::find(line.begin(), line.end(), option) != line.end();
    };
    for (const auto& group : EITHER)
        if (std::any_of(group.begin(), group.end(), said))
            std::erase_if(
                all, [&](const std::string& s) { return std::find(group.begin(), group.end(), s) != group.end(); });
    // a GPU that writes does not go with these
    if (said("--npu") || said("--cpu")) std::erase(all, "--write-gpu");
    all.insert(all.end(), line.begin(), line.end());
    return all;
}

} // namespace tridrake
