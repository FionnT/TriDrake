// Number formats. Model files come in any of ggml's formats, the processors compute with a few:
//
//   experts                                  tiles of 2, 3, 4, 5, 6 or 8 bits (math/tiles.h), one copy for all processors.
//                                            The CPU alone can also use the rows of Q4_K, Q5_K and Q6_K as they are in the file.
//   attention, DeltaNet, the shared expert   Q8_0, Q4_0 or Q4_1
//   output head                              Q6_K, Q8_0, Q4_0 or Q4_1
//   hyper-connections                        Q8_0
//   index of the attention, n-gram layer     BF16
//   tables of embeddings                     any, they are read row by row
//   everything else                          F32
//
// Model::load converts what a file has in another format, so the rest of the program meets only these. A weight that is in one of them already is
// used where it lies in the file.
#pragma once
#include "ggml.h"
#include <cstdint>
#include <string>

namespace tridrake {

// Whether TriDrake can use weights in this format. NVFP4 and F8_E4M3 are refused: their files hold a further scale for each weight.
bool supported(ggml_type file);

// what to convert a tensor of the model to; its own type if it can stay
ggml_type working_type(const std::string& name, ggml_type file);

// values as floats; ggml has no function for those that are floats already
void to_floats(ggml_type from, const uint8_t* in, float* out, int64_t n);

// `rows` rows of n values each. Exact if the new format has room for the values: 4 bits in Q4_1, every format with one scale for 32 small whole
// numbers in Q8_0.
void convert_rows(ggml_type from, const uint8_t* in, ggml_type to, uint8_t* out, int64_t rows, int n);

// The tile format for experts, or other matrices, of a file format, and 32 rows of n inputs as tiles. Q4_0 may also become tiles of Q4_K, if other
// matrices need the minimum (Model::minimums).
ggml_type tile_type(ggml_type file);
bool tiles_are_exact(ggml_type file); // up to the rounding of scales to 16 bits
void pack_strip(ggml_type file, const uint8_t* rows, size_t row_bytes, int n, uint8_t* tiles, ggml_type to);

inline void pack_strip(ggml_type file, const uint8_t* rows, size_t row_bytes, int n, uint8_t* tiles) {
    pack_strip(file, rows, row_bytes, n, tiles, tile_type(file));
}

} // namespace tridrake
