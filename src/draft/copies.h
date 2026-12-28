// Guesses without a model: where the last tokens stood before in the text, what followed them then often follows again. When the model changes a file, most of
// the answer already stands in the prompt.
#pragma once
#include <cstdint>
#include <vector>

namespace tridrake {

class Copies {
public:
    static constexpr int KEY = 8;        // so many tokens must be the same before anything is copied
    static constexpr int CERTAIN = 12;   // from so many on, more than USUAL are copied
    static constexpr int USUAL = 4;      // guesses, as many as the draft model makes
    static constexpr int STRICTEST = 32; // after wrong copies more tokens must be the same, up to so many

    // The text goes on. `text` is all of it; what was there at the last call must still be the same.
    void follow(const std::vector<int>& text);
    // Guesses for the tokens after `next`, which is known but not in the text yet. Returns how many, 0 if there is nothing to copy.
    int guess(int next, int most, int* out);
    void result(int right); // so many of the last guesses were right

private:
    static constexpr int WIDE = KEY - 1; // the key's tokens that are in the text; the last one is `next`

    size_t slot(const int* before, int last) const;
    int same_before(int at, int next) const; // how many tokens before `at` equal those at the end, `next` included

    std::vector<int> all;
    std::vector<int>
        behind; // hash of KEY tokens -> the place after the last ones; a later one takes the place, so guess() compares
    int need = KEY;
};

} // namespace tridrake
