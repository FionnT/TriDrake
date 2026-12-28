// What the lab's jobs share: reference files, reading on the CPU, scoring, timing
#pragma once
#include "base/leave.h"
#include "base/options.h"
#include "meter.h"
#include "run/generate.h"
#include "run/prompt_reader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace tridrake::lab {

template <class T> std::vector<T> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) {
        printf("cannot open %s\n", p.c_str());
        leave(4);
    }
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), v.size() * sizeof(T));
    return v;
}

std::vector<std::string> split(const std::string& list, char by);
std::string file_name(const std::string& path);

// "most/sure/list/rest": guesses per pass, the certainty they need, and how many token ids the drafter may choose from (0 = all)
struct Policy : DraftPolicy {
    int list = 32768;
    explicit Policy(const std::string& text);
};

// "text[:split,...];...": each text up to each split or to its end, splits in rising order
struct TextAt {
    std::string name;
    std::vector<int> ids; // the whole text
    int cut;              // how much of it to read
    bool first;           // the first split of its text
};

std::vector<TextAt> texts_at(const std::string& ref, const std::string& list);

// what the jobs work on. ref = folder with reference texts and llama.cpp's results
struct Bench {
    Model& M;
    Engine& e;
    std::string ref;
};

struct DraftBench : Bench {
    Drafter& d;
};

struct NpuBench : DraftBench {
    Reader& r;
    double born; // when the program started
};

// the CPU reads a text into an empty (reset) engine; the drafter, if any, gets the features of the last tokens
void read_cpu(Engine& e, Drafter* d, const std::vector<int>& t);
// generate() between two readings of the power meter, with fresh stage times
Generated measured(Engine& e, Drafter* d, int next, int count, DraftPolicy policy, Meter& m,
                   std::vector<std::pair<float, bool>>* calib = nullptr);
// the first tokens as text on one line
std::string preview(const Model& M, const std::vector<int>& ids, int most = 40);

// minus the logarithm of the probability of tok
double nll_of(const float* logits, int tok);
// feed tokens [from, to) and score each token that follows one of them
void score(Engine& e, const std::vector<int>& t, int from, int to, float* out);
// mean change of perplexity with its error bar, from the change of every token's score
void print_change(const char* what, const std::vector<double>& v);

double relative_error(const float* a, const float* b, size_t n);
double relative_error(const f16* a, const f16* b, size_t n);

void clear_times(Engine& e);
void print_stages(Engine& e, int passes, double ms);
void print_timing(const Reader& r, int n);

// Two draft models write the same tokens from the same state; they take turns in going first. The texts must be equal, so tokens per pass
// compare exactly.
struct DraftDuel {
    static constexpr int COUNT = 128, PLAIN = 32, RECORD = 200;

    DraftDuel(Engine& e, Drafter& ours, Drafter& other) : d{&ours, &other}, e(e) {}

    void write(const std::string& name); // from the engine's state, which is the same afterwards
    // instead: both models' guesses at every one of the next `count` tokens, whoever would have drafted there, one line each:
    // name, tokens read, the token itself, then 7 guesses with their probabilities from ours and 7 from the other (scripts/replay.py)
    void record(const std::string& name, FILE* to, int count);
    int result() const; // prints the totals; 0 if all texts were equal and both models guessed

    Drafter* const d[2];

private:
    Engine& e;
    double ms[2] = {}, plain_ms = 0;
    int tokens[2] = {}, passes[2] = {}, guessed[2] = {}, kept[2] = {}, plain = 0, states = 0, different = 0;
};

// ---- jobs; each returns 0 if all is well
int check(Bench b);
int nll(Bench b, const std::string& names);
int widths(Bench b);
int speed(Bench b, const std::string& files, int gen, int rows);
int tiles(Model& M);
int formats(const Model& M, double load_ms);
int recurrence();
int longref(Bench b, const std::string& list);
int drafts(DraftBench b);
int saved(DraftBench b, const std::string& file, const std::string& folder);
int draft(DraftBench b, const std::string& files, int gen, const std::string& policies);
int versus(DraftBench b, const std::string& model, const std::string& list, const std::string& record);
int npu_job(NpuBench b, const std::string& job, const std::string& args);
int pictures(Bench b, const std::string& names);
int encode(const std::string& processor, const std::string& file, const std::string& ref, const std::string& folder,
           const std::string& names);
int layer_reference(Bench b, const std::string& name, int layers);
int layers_on(bool gpu, const Model& M, const std::string& ref, const std::string& name, int layers, int batch,
              int from);

constexpr int WIN = 384; // tokens scored after each split of a long text

} // namespace tridrake::lab
