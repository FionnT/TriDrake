// Pictures as clients send them
#include "base/base64.h"
#include "serve/request.h"

namespace tridrake {

void show_base64(Message& m, const std::string& data) {
    auto file = std::make_shared<std::string>();
    if (!from_base64(data, *file) || file->empty()) throw BadRequest("a picture is not valid base64");
    m.pictures.push_back({m.text.size(), std::move(file)});
}

void show(Message& m, const std::string& url, const std::string& detail) {
    if (url.rfind("data:", 0) != 0)
        throw BadRequest("this server fetches nothing from the internet: send the picture itself, as a \"data:\" URL");
    const size_t comma = url.find(',');
    if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
        throw BadRequest("a picture's \"data:\" URL must be in base64");
    show_base64(m, url.substr(comma + 1));
    if (detail == "low") m.pictures.back().most = 256; // OpenAI: 512 x 512 pixels
}

void leave_out(Message& m, const std::string& what, const std::string& why) {
    if (!m.text.empty() && (m.pictures.empty() || m.pictures.back().at < m.text.size())) m.text += "\n";
    m.text += "[" + what + " left out: " + why + "]";
}

void show_if_possible(Message& m, const std::string& what, const std::function<void()>& add) {
    if (m.role != Message::TOOL) return add();
    try {
        add();
    } catch (const BadRequest& e) {
        leave_out(m, what, e.what());
    } catch (const Json::exception&) {
        leave_out(m, what, "it came without its data");
    }
}

} // namespace tridrake
