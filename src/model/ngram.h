// The n-gram table: 160 million rows of 128 values on the SSD (11.5 GB). A token reads 16 of them, chosen by hashes of the last two and three tokens.
#pragma once
#include "model/pictures.h"
#include "model/weights.h"
#include <cstdint>
#include <semaphore>
#include <thread>
#include <vector>

namespace tridrake {

constexpr int NGRAM_ROWS = 16, NGRAM_WIDTH = 128; // together N_EMBD values per token
constexpr int64_t NGRAM_TABLE = 160003086;        // rows that can be chosen; files hold a few more

// the rows of the token at position p; token(i) gives the token at position i <= p
template <class F> void ngram_ids(F&& token, int p, int64_t* ids) {
    constexpr uint64_t MULTIPLIER[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    constexpr int64_t FIRST[16] = {0,         10000019,  20000098,  30000201, 40000322,  50000461,
                                   60000602,  70000771,  80000960,  90001183, 100001412, 110001659,
                                   120001912, 130002173, 140002444, 150002747};
    constexpr int64_t SIZE[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                  10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    static_assert(FIRST[15] + SIZE[15] == NGRAM_TABLE);
    constexpr int END = 248044; // the end of a text hides everything before it
    uint64_t c[3] = {uint64_t(word_of(token(p)))};
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int t = cut || p - s < 0 ? -1 : word_of(token(p - s));
        cut = cut || t < 0 || t == END;
        c[s] = cut ? END : t;
    }
    for (int g = 2; g <= 3; ++g) {
        uint64_t x = c[0] * MULTIPLIER[0];
        for (int j = 1; j < g; ++j) x ^= c[j] * MULTIPLIER[j];
        for (int h = (g - 2) * 8; h < (g - 1) * 8; ++h) ids[h] = int64_t(x % uint64_t(SIZE[h])) + FIRST[h];
    }
}

// The rows of tokens [from, from + n) of a text as floats, [n][N_EMBD]; reads them from the SSD all at once. If that fails: Model::rows_missing.
void ngram_rows(const Model& M, const int* text, int from, int n, float* out);

// The same for one token on a thread of its own, while the caller does something else. 16 rows that are not in memory take 2 ms.
class NgramAhead {
public:
    explicit NgramAhead(const Model& M);
    ~NgramAhead();

    void start(std::vector<int> text, float* out); // the last token's rows; wait() for the one before first
    void wait();

private:
    const Model& M;
    std::vector<int> text;
    float* out = nullptr;
    bool busy = false, quit = false;
    std::binary_semaphore go{0}, done{0};
    std::thread thread;
};

} // namespace tridrake
