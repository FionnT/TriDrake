// Dimensions of Qwen4-35B-A3B
#pragma once

namespace tridrake {

constexpr int N_LAYER = 40;     // every fourth layer (3, 7, ... 39) has sparse attention, the others a gated DeltaNet
constexpr int N_SPARSE = 10;    // sparse-attention layers
constexpr int N_EMBD = 2048;    // width of one stream
constexpr int N_STREAM = 4;     // hyper-connection streams
constexpr int N_LOW = 256;      // inner width of the hyper-connection gates
constexpr int N_EXPERT = 256;   // experts per layer
constexpr int N_ACTIVE = 8;     // experts used per token
constexpr int N_FF = 512;       // inner width of one expert
constexpr int N_KV_HEAD = 2;    // key/value heads
constexpr int N_Q_HEAD = 16;    // query heads, eight per key/value head
constexpr int HEAD_DIM = 256;   // width of an attention head
constexpr int BLOCK = 4;        // tokens per block of the sparse-attention index
constexpr int N_PICK = 512;     // blocks a token attends to
constexpr int N_VOCAB = 248320; // rows of the output head
constexpr float NORM_EPS = 1e-6f;

// context sizes are multiples of 256 tokens, as in llama.cpp
inline int round_context(int tokens) {
    return (tokens + 255) & ~255;
}

inline bool is_sparse(int layer) {
    return layer % 4 == 3;
}

} // namespace tridrake
