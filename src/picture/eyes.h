// From picture files to pieces in the text: unpacking, scaling, and encoding when the pieces are about to be read.
//
// A client sends the whole conversation with every request, pictures included. Most of it has been read already, and then nothing has to be encoded.
#pragma once
#include "accel/session.h"
#include "model/pictures.h"
#include "picture/encoder.h"
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tridrake {

// where a network can run besides the CPU
struct Seat {
    Device device;           // dev = nullptr: only on the CPU
    Session* lock = nullptr; // of its library
    const char* name = "CPU";
};

class Eyes {
public:
    // More make a picture sharper and slower to encode. The model takes up to MOST_PIECES.
    static constexpr int USUAL_PIECES = 2116; // as in llama.cpp: about 1,470 x 1,470 pixels

    // seat: asked before every picture, because a processor may still be starting
    Eyes(Pictures& pictures, std::string encoder_file, std::function<Seat()> seat)
        : pictures(pictures), file(std::move(encoder_file)), seat(std::move(seat)) {}

    // is this the right encoder? Returns an error text, or an empty string
    std::string check() const { return PictureEncoder::check(file); }

    struct Seen {
        Picture picture;
        std::shared_ptr<const Image> pixels; // whoever is going to read the text keeps them until then
    };

    // The picture's place among all others, and its shape. For any thread. Returns an error text, or an empty string.
    std::string look(const std::string& picture_file, int most, Seen& out);

    // Before tokens [from, end) of a text are read: makes the vectors for the pictures among them that have none. Only for the thread that reads.
    std::string see(const std::vector<int>& text, int from);

    // after reading: vectors that nobody has used for long are forgotten
    void rest() { pictures.drop(KEEP); }

    // GiB of the device's memory that the encoder may still take: all of it, only what it works with, or nothing if it runs on the CPU
    double will_take() const {
        const double working = 0.35 * std::max(1., double(most) / USUAL_PIECES);
        return on_device ? working : no_device ? 0 : 0.65 + working;
    }

    int most = USUAL_PIECES; // in a picture

    // what see() has done; whoever wants to know sets them back to 0
    int encoded = 0;
    double ms = 0;
    const char* where = "";

private:
    static constexpr size_t KEEP = size_t(256) << 20; // bytes of vectors: 32,000 pieces
    static constexpr size_t PIXELS = 32;              // pictures whose pixels stay at hand

    std::string encode(const Image& image, std::vector<float>& vectors);
    std::string encode_on(const Seat& s, const Image& image, std::vector<float>& vectors);

    Pictures& pictures;
    const std::string file;
    const std::function<Seat()> seat;
    PictureEncoder encoder;
    bool on_device = false, no_device = false; // the encoder is open there; it must not be used any more
    const char* device_name = "";

    std::mutex lock;
    std::map<int, std::weak_ptr<const Image>> pixels; // by the picture's first number
    std::vector<Seen> recent;                         // the newest at the end
};

} // namespace tridrake
