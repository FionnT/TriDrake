// Pictures in a text. The encoder turns every 32 x 32 pixels into one vector, and each of these pieces is a token of the text. Its number lies above
// the vocabulary and belongs to this picture and this place in it. So two texts are equal exactly if their words and their pictures are, and
// everything that compares texts needs to know nothing about pictures.
#pragma once
#include "model/spec.h"
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tridrake {

constexpr int FIRST_PIECE = 1 << 20; // token numbers from here on are pieces of pictures
constexpr int PICTURE_WORD = 248056; // <|image_pad|>, which the n-gram layer sees instead of them
constexpr int MOST_PIECES = 4096;    // in one picture
static_assert(FIRST_PIECE > N_VOCAB);

inline bool is_piece(int token) {
    return token >= FIRST_PIECE;
}

inline int word_of(int token) {
    return is_piece(token) ? PICTURE_WORD : token;
}

struct Picture {
    int first = 0;          // token number of the piece at the top left; the others follow row by row
    int wide = 0, high = 0; // in pieces
    std::string key;        // tells pictures apart: a hash of the file

    int pieces() const { return wide * high; }

    int steps() const { return wide > high ? wide : high; } // so far do the positions of the text go on
};

// All pictures that this process has seen. For any thread. Their numbers are never used again. The vectors may be dropped, 8 KB per piece.
class Pictures {
public:
    static constexpr size_t PIECE_BYTES = size_t(N_EMBD) * sizeof(float);

    // the picture with this key, new or known. vectors: [pieces][N_EMBD]; empty: only its shape is known. pieces() = 0: there is no number left
    Picture add(const std::string& key, int wide, int high, std::vector<float> vectors);
    bool find(const std::string& key, Picture& p) const; // whether it is known with its vectors; that counts as a use
    Picture of(int piece) const;                         // the picture of this token; pieces() = 0: unknown
    bool copy(int piece, float* out) const;              // false: its vectors are not there
    void drop(size_t most); // forgets the vectors that were unused for longest, until `most` bytes are left

    bool any() const; // has there been one yet?

private:
    struct Entry {
        Picture p;
        std::vector<float> vectors;
        mutable uint64_t used = 0;
    };

    const Entry* entry(int piece) const;

    mutable std::mutex lock;
    std::vector<std::unique_ptr<Entry>> all; // in the order of their numbers
    mutable uint64_t clock = 0;
};

// The position of a token for the rotary embedding. For words the three are equal.
struct Axes {
    int time, row, column;

    bool plain() const { return time == row && time == column; }
};

// The positions of a text's tokens. Without pictures the position is the place in the text. The pieces of a picture all stand at the same time, and
// differ in row and column. After it the text goes on behind its longer side, so that it uses up fewer positions than it has pieces.
class Positions {
public:
    Positions() = default;

    Positions(const Pictures& pictures, const int* text, int n) { extend(pictures, text, 0, n); }

    // tokens [from, from + n) of the text; t points to the first of them. Words need not be told.
    void extend(const Pictures& pictures, const int* t, int from, int n);
    void shorten(int n); // the text has only n tokens now

    bool plain() const { return stretches.empty(); }

    Axes at(int place) const;

private:
    struct Stretch {
        int from, position; // of the first piece
        int pieces, wide, steps;
    };

    std::vector<Stretch> stretches;
};

} // namespace tridrake
