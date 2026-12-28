// Picture files as pixels, and the size at which the model sees them
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tridrake {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb; // [h][w][3]
};

// Unpacks a picture file with what Windows has for it: PNG, JPEG, GIF (the first frame), BMP, TIFF, and WebP where its codec is installed. Photos
// are turned upright. What is transparent becomes white. Returns an error text, or an empty string.
std::string decode_image(const void* file, size_t bytes, Image& out);

constexpr int PIECE_PIXELS = 32; // the side of the square that becomes one vector

// How many pieces wide and high a picture will be: its own size, rounded, or less if that is more than `most` pieces, or more if it is tiny.
// The shape stays nearly the same. This is what the model was trained with.
void picture_size(int w, int h, int most, int& wide, int& high);

// scaled as Pillow does it (bicubic), bit for bit, because the model's own tools use that
Image scaled(const Image& from, int w, int h);

} // namespace tridrake
