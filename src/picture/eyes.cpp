#include "picture/eyes.h"
#include "accel/room.h"
#include "base/clock.h"
#include <algorithm>
#include <cstdio>

namespace tridrake {

// 128 bits are enough to tell pictures apart; nobody gains anything by making two that look the same to their own computer
static std::string key_of(const std::string& file, int most) {
    uint64_t a = 14695981039346656037ull, b = 0x9E3779B97F4A7C15ull ^ file.size();
    for (unsigned char c : file) {
        a = (a ^ c) * 1099511628211ull;
        b = (b + c) * 0xD6E8FEB86659FD93ull;
        b ^= b >> 32;
    }
    char s[64];
    snprintf(s, sizeof s, "%016llx%016llx-%d", (unsigned long long) a, (unsigned long long) b, most);
    return s;
}

std::string Eyes::look(const std::string& picture_file, int limit, Seen& out) {
    limit = std::clamp(limit, 8, most);
    const std::string key = key_of(picture_file, limit);
    {
        std::lock_guard<std::mutex> hold(lock);
        const auto it = std::find_if(recent.begin(), recent.end(), [&](const Seen& s) { return s.picture.key == key; });
        if (it != recent.end()) {
            std::rotate(it, it + 1, recent.end());
            out = recent.back();
            return "";
        }
    }
    Image image;
    if (std::string s = decode_image(picture_file.data(), picture_file.size(), image); !s.empty()) return s;
    if (std::max(image.w, image.h) > 200 * std::min(image.w, image.h))
        return "the picture is more than 200 times as long as wide";
    int wide, high;
    picture_size(image.w, image.h, limit, wide, high);
    out.pixels = std::make_shared<const Image>(scaled(image, wide * PIECE_PIXELS, high * PIECE_PIXELS));
    out.picture = pictures.add(key, wide, high, {});
    if (!out.picture.pieces()) return "this program has seen too many pictures; start it again";
    std::lock_guard<std::mutex> hold(lock);
    pixels[out.picture.first] = out.pixels;
    recent.push_back(out);
    if (recent.size() > PIXELS) recent.erase(recent.begin());
    return "";
}

// When memory was short, a GPU may compute nonsense from then on without any error (accel/room.h). So its vectors count only if it still adds correctly.
std::string Eyes::encode_on(const Seat& s, const Image& image, std::vector<float>& vectors) {
    if (!on_device)
        if (std::string problem = encoder.open(file, s.device, s.lock); !problem.empty()) return problem;
    on_device = true;
    device_name = s.name;
    if (std::string problem = encoder.encode(image, vectors); !problem.empty()) return problem;
    return s.lock && s.lock->right() ? "" : "the processor computes nonsense";
}

std::string Eyes::encode(const Image& image, std::vector<float>& vectors) {
    const Seat s = no_device ? Seat{} : seat();
    if (s.device.dev) {
        const double floor = PictureEncoder::must_stay_free(s.device);
        const bool room = !graphics_room_is_gone(floor + will_take());
        const std::string problem = room ? encode_on(s, image, vectors) : PictureEncoder::NO_ROOM;
        if (problem.empty()) return "";
        fprintf(stderr, "pictures: %s; the CPU encodes them\n", problem.c_str());
        if (s.lock) s.lock->doubtful = true; // whoever uses the processor next checks it first
        no_device = problem != PictureEncoder::NO_ROOM; // there may be room again for the next picture
    }
    on_device = false;
    if (encoder.on_cpu()) return encoder.encode(image, vectors);
    const std::string problem = encoder.open(file);
    return problem.empty() ? encoder.encode(image, vectors) : problem;
}

std::string Eyes::see(const std::vector<int>& text, int from) {
    const double t = now_ms();
    std::vector<float> have(N_EMBD);
    for (int i = from; i < (int) text.size(); ++i) {
        if (!is_piece(text[i])) continue;
        const Picture p = pictures.of(text[i]);
        if (!p.pieces()) return "a picture in this text is unknown";
        if (!pictures.copy(text[i], have.data())) {
            std::shared_ptr<const Image> image;
            {
                std::lock_guard<std::mutex> hold(lock);
                if (const auto it = pixels.find(p.first); it != pixels.end()) image = it->second.lock();
            }
            if (!image) return "a picture has to be read again, but it is not at hand any more";
            std::vector<float> vectors;
            if (std::string s = encode(*image, vectors); !s.empty()) return s;
            pictures.add(p.key, p.wide, p.high, std::move(vectors));
            ++encoded;
        }
        i += p.first + p.pieces() - 1 - text[i]; // to its last piece
    }
    ms += now_ms() - t;
    where = on_device ? device_name : "CPU";
    return "";
}

} // namespace tridrake
