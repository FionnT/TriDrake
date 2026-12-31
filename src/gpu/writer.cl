// Writing on the GPU: steps of T tokens (1 to 7) through all layers, see gpu/writer.h.
//
// What limits a step is memory: 3.1 GB of weights for one token, 0.7 GB more for each further one. So every program does a whole piece of a layer,
// and the T tokens of a step share each weight that is read. The mathematics is that of src/cpu; names follow it where they can.
//
// Quantized weights lie as the NPU's tiles, 32 rows x 32 inputs (math/tiles.h). A workgroup computes 32 rows: 8 lanes side by side take 4 rows
// each, and 8 such groups share the inputs. Inputs come in 8 bits, in blocks of 32 with a scale of their own: [token][block][8 words].

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

#define KERNEL __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((qcom_reqd_sub_group_size("half"))) kernel void
// The same with two waves of 64 lanes. A computing unit holds up to 16 waves, and it takes many of them to hide how long memory takes: programs that need
// only 64 groups get twice as many waves this way.
#define WIDE_KERNEL __attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((qcom_reqd_sub_group_size("half"))) kernel void
#define UNROLL _Pragma("unroll")
#define LOOP _Pragma("unroll 1") // for loops over tiles: written out, they no longer fit the registers and the instruction cache
#define EACH_TOKEN UNROLL for (int t = 0; t < T; ++t)
#define FENCE barrier(CLK_LOCAL_MEM_FENCE)

#define N_EMBD 2048
#define N_VOCAB 248320
#define CONV 8192       // channels of the convolutions
#define RING 64         // positions kept for them
#define EPS 1e-6f

// What changes from step to step, written by the CPU: position of the first token, the same counted from where the GPU began, and whether the DeltaNet
// states have to take in a block of updates first (for settle: how many tokens they have taken in)
#define POS now[0]
#define FIRST now[1]
#define FOLD now[2]

// The host defines what the model file needs (GpuSteps::formats):
//   DENSE    bits of the matrices outside the experts: 8, 4, or for 4 bits without a minimum (Q4_0) 40, or 41 if the
//            tiles lie in pairs: only the GPU reads those. If a file has both, all of this is compiled twice: programs that can do either are
//            several times slower from 3 tokens on.
//   HEAD     bits of the output head: 6, 4, 40, 41 or 8
//   ROUTER16 the router's weights are BF16
//   EXPERT8  some experts have 8 bits
//   BETA_ALPHA  in some layers ssm_beta_alpha has other bits than attn_qkv_gate
// And it adds lines at the end that make the programs for the experts: EXPERT_UP, EXPERT_UP_MIXED and EXPERT_DOWN with their bits.
#ifndef DENSE
#define DENSE 8
#endif
#ifndef HEAD
#define HEAD 6
#endif

typedef __read_only image1d_buffer_t weights;
#define TEXEL(i) read_imageui(w, (int) (i))

// ---- one tile: 4 rows (the lane's quad) times 32 inputs of one token

inline int4 dot4(uint4 rows, uint x, int4 sum) {
    sum.x = dot_acc_sat_4x8packed_ss_int(rows.x, x, sum.x);
    sum.y = dot_acc_sat_4x8packed_ss_int(rows.y, x, sum.y);
    sum.z = dot_acc_sat_4x8packed_ss_int(rows.z, x, sum.z);
    sum.w = dot_acc_sat_4x8packed_ss_int(rows.w, x, sum.w);
    return sum;
}

#define TILE2 21        // texels of a tile
#define TILE3 32
#define TILE4 40
#define TILE40 36       // Q4_0
#define TILE41 36
// Where the numbers and the scales of tile n of 40 or 41 lie; b: 36 n texels behind the matrix's first. The GPU fetches lines of 8 texels, and of 40 every
// second tile begins in the middle of one, so that all its fetches take two. A pair of 41 has the numbers of both tiles first, then the scales of both.
#define NUMBERS40(b, n) (b)
#define SCALES40(b, n) ((b) + 32)
#define NUMBERS41(b, n) ((b) - ((n) & 1) * 4)
#define SCALES41(b, n) ((b) + 64 - ((n) & 1) * 32)
#define TILE5 48
#define TILE6 56
#define TILE8 68
#define LOW 0x0F0F0F0Fu
#define HIGH 0xF0F0F0F0u
#define TWO 0x03030303u
#define ONES 0x01010101u

inline float4 halves(uint4 two, int quad) {
    return convert_float4(as_half4(quad & 1 ? two.hi : two.lo));
}

// Q8_0 for all tokens of the step. in: the block's 8 words of the first token, those of the next tokens `apart` fours of words behind. They are loaded
// where they are used: all at once they need more registers than a lane has. d: the tokens' steps
inline void tile8(weights w, int b, int quad, global const uint4* in, int apart, const float* d, float4* acc) {
    int4 raw[T];
    {
        const uint4 r0 = TEXEL(b + quad), r1 = TEXEL(b + 8 + quad), r2 = TEXEL(b + 16 + quad), r3 = TEXEL(b + 24 + quad);
        EACH_TOKEN {
            const uint4 x = in[t * apart];
            raw[t] = dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))));
        }
    }
    {
        const uint4 r0 = TEXEL(b + 32 + quad), r1 = TEXEL(b + 40 + quad), r2 = TEXEL(b + 48 + quad), r3 = TEXEL(b + 56 + quad);
        EACH_TOKEN {
            const uint4 x = in[t * apart + 1];
            raw[t] = dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, raw[t]))));
        }
    }
    const float4 scale = halves(TEXEL(b + 64 + quad / 2), quad);
    EACH_TOKEN acc[t] += convert_float4(raw[t]) * (scale * d[t]);
}

// a word of Q6_K: v - 32 as signed bytes. Bit 5 goes, and where it was not set the upper three bits are set.
inline uint4 six(uint4 low, uint4 high) {
    const uint4 n = ~high & 0x02020202u;
    return low | ((high & 0x01010101u) << 4) | (n << 4) | (n << 5) | (n << 6);
}

// for all tokens, as tile8
inline void tile6(weights w, int b, int quad, global const uint4* in, int apart, const float* d, float4* acc) {
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 h = TEXEL(b + 32 + e * 8 + quad), y0 = TEXEL(b + e * 16 + quad), y1 = TEXEL(b + e * 16 + 8 + quad);
        const uint4 r0 = six(y0 & LOW, h), r1 = six((y0 >> 4) & LOW, h >> 2), r2 = six(y1 & LOW, h >> 4), r3 = six((y1 >> 4) & LOW, h >> 6);
        const float4 scale = halves(TEXEL(b + 48 + e * 4 + quad / 2), quad);
        EACH_TOKEN {
            const uint4 x = in[t * apart + e];
            acc[t] += convert_float4(dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))))) * (scale * d[t]);
        }
    }
}

// Q4_0: numbers from -8 to 7, kept 8 higher. In the upper half of a byte and with that bit turned they are 16 times the number with its sign, so nothing has
// to be taken off afterwards, and there is no minimum to read. The scale, one for all 32 inputs of a row, is a sixteenth.
#define SIXTEEN_TIMES(texel, r0, r1) const uint4 y = texel ^ 0x88888888u, r0 = (y << 4) & HIGH, r1 = y & HIGH;
#define A_SIXTEENTH(at) (halves(TEXEL((at) + quad / 2), quad) * 0.0625f)

#if DENSE >= 40 || HEAD >= 40
// with the arguments of tile8, and where the scales lie
inline void tile40_alone(weights w, int b, int scales, int quad, global const uint4* in, int apart, const float* d, float4* acc) {
    global const uint2* words = (global const uint2*) in;
    const float4 scale = A_SIXTEENTH(scales);
    LOOP for (int p = 0; p < 4; ++p) {
        SIXTEEN_TIMES(TEXEL(b + p * 8 + quad), r0, r1)
        EACH_TOKEN {
            const uint2 x = words[t * apart * 2 + p];
            acc[t] += convert_float4(dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))) * (scale * d[t]);
        }
    }
}
#endif

#if DENSE == 4 || HEAD == 4
// 4 bits with the arguments of tile8. Two words of the rows at a time, and the rows' minimum with them: anything that waits in registers until the
// end of the tile makes steps of 5 tokens twice as slow.
inline void tile4_alone(weights w, int b, int quad, global const uint4* in, int apart, const float* d, float4* acc) {
    global const uint2* words = (global const uint2*) in;
    const half8 z = as_half8(TEXEL(b + 32 + quad));
    LOOP for (int p = 0; p < 4; ++p) {
        const uint4 y = TEXEL(b + p * 8 + quad), r0 = y & LOW, r1 = (y >> 4) & LOW;
        const float4 scale = convert_float4(z.even), least = convert_float4(z.odd);
        EACH_TOKEN {
            const uint2 x = words[t * apart * 2 + p];
            const int sum = dot_acc_sat_4x8packed_ss_int(x.y, 0x01010101u, dot_acc_sat_4x8packed_ss_int(x.x, 0x01010101u, 0));
            acc[t] += (convert_float4(dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))) * scale + least * (float) sum) * d[t];
        }
    }
}
#endif

// tile n of the matrix at `at`, one of those outside the experts and the hyper-connections
#if DENSE == 8
#define DENSE_TILE(w, at, n, ...) tile8(w, at + (n) * TILE8, __VA_ARGS__)
#elif DENSE == 40
#define DENSE_TILE(w, at, n, ...) tile40_alone(w, NUMBERS40(at + (n) * TILE40, n), SCALES40(at + (n) * TILE40, n), __VA_ARGS__)
#elif DENSE == 41
#define DENSE_TILE(w, at, n, ...) tile40_alone(w, NUMBERS41(at + (n) * TILE41, n), SCALES41(at + (n) * TILE41, n), __VA_ARGS__)
#else
#define DENSE_TILE(w, at, n, ...) tile4_alone(w, at + (n) * TILE4, __VA_ARGS__)
#endif

#if HEAD == 6
#define HEAD_TILE(w, at, n, ...) tile6(w, at + (n) * TILE6, __VA_ARGS__)
#elif HEAD == 4
#define HEAD_TILE(w, at, n, ...) tile4_alone(w, at + (n) * TILE4, __VA_ARGS__)
#elif HEAD == 40
#define HEAD_TILE(w, at, n, ...) tile40_alone(w, NUMBERS40(at + (n) * TILE40, n), SCALES40(at + (n) * TILE40, n), __VA_ARGS__)
#elif HEAD == 41
#define HEAD_TILE(w, at, n, ...) tile40_alone(w, NUMBERS41(at + (n) * TILE41, n), SCALES41(at + (n) * TILE41, n), __VA_ARGS__)
#else
#define HEAD_TILE(w, at, n, ...) tile8(w, at + (n) * TILE8, __VA_ARGS__)
#endif

// ---- small pieces

// as gather() below, for 128 lanes
inline float4 gather_wide(local const float4* shares, int quad) {
    float4 sum = 0.0f;
    UNROLL for (int s = 0; s < 16; ++s) sum += shares[s * 8 + quad];
    return sum;
}

// the 8 lanes with the same quad add up what they have; valid in lanes 0 to 7
inline float4 gather(local const float4* shares, int quad) {
    float4 sum = 0.0f;
    UNROLL for (int s = 0; s < 8; ++s) sum += shares[s * 8 + quad];
    return sum;
}

// Every lane of a wave has one float4 per token; afterwards lane 8 t has the sum for token t. Much faster than one reduction per number. m: [T][64]
inline float4 total(const float4* x, local float4* m) {
    const int lane = get_sub_group_local_id(), t = lane / 8, i = lane % 8;
    EACH_TOKEN m[t * 64 + lane] = x[t];
    FENCE;
    float4 sum = 0.0f;
    if (t < T) UNROLL for (int k = 0; k < 8; ++k) sum += m[t * 64 + i * 8 + k];
    FENCE;
    if (t < T) m[t * 64 + i] = sum;
    FENCE;
    if (t < T && i == 0) UNROLL for (int k = 1; k < 8; ++k) sum += m[t * 64 + k];
    return sum;
}

// the same for 8 values of one token, in lane 0. m: [64]
inline float8 total8(float8 x, local float8* m) {
    const int lane = get_sub_group_local_id();
    m[lane] = x;
    FENCE;
    if (lane < 8) UNROLL for (int k = 1; k < 8; ++k) x += m[k * 8 + lane];
    FENCE;
    if (lane < 8) m[lane] = x;
    FENCE;
    if (lane == 0) UNROLL for (int k = 1; k < 8; ++k) x += m[k];
    return x;
}
inline float8 most8(float8 x, local float8* m) {
    const int lane = get_sub_group_local_id();
    m[lane] = x;
    FENCE;
    if (lane < 8) UNROLL for (int k = 1; k < 8; ++k) x = fmax(x, m[k * 8 + lane]);
    FENCE;
    if (lane < 8) m[lane] = x;
    FENCE;
    if (lane == 0) UNROLL for (int k = 1; k < 8; ++k) x = fmax(x, m[k]);
    return x;
}

inline float largest(float4 x) {
    x = fabs(x);
    return max(max(x.x, x.y), max(x.z, x.w));
}

// 8 lanes hold a block of 32 values, 4 each. big: 8 floats of local memory that hold every lane's largest(). Returns the block's step.
inline float step_of(local const float* big) {
    float m = 0.0f;
    UNROLL for (int i = 0; i < 8; ++i) m = max(m, big[i]);
    return m / 127.0f;
}

inline uint to_word(float4 x, float step) {
    return as_uint(convert_char4_sat_rte(x * (step > 0.0f ? 1.0f / step : 0.0f)));
}

inline float sum_of(uint word) {
    return (float) dot_acc_sat_4x8packed_ss_int(word, 0x01010101u, 0);
}

inline float4 sigmoid4(float4 x) { return 1.0f / (1.0f + exp(-x)); }
inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }

// ---- residual streams
//
// S: [T][4][N_EMBD]. For the next mix they are kept times the norm's weights in 8 bits: hq [T][256][8], hd their steps and hs the sums of the
// squares of S, both [T][256]. The norm itself, one factor per stream, is applied where they are used.

// Lanes 0 to 31 hold block j of the streams of one token, 8 lanes for each. big, squares: [32]
inline void keep_streams(int lane, int t, int j, float4 x, global const float* nw, global uint* hq, global float* hd, global float* hs,
                         local float* big, local float* squares) {
    const int c = lane / 8, quad = lane % 8;
    float4 v = 0.0f;
    if (lane < 32) {
        v = x * vload4(0, nw + c * N_EMBD + j * 32 + quad * 4);
        big[lane] = largest(v);
        squares[lane] = dot(x, x);
    }
    FENCE;
    if (lane < 32) {
        const float step = step_of(big + c * 8);
        const int at = t * 256 + c * 64 + j;
        hq[at * 8 + quad] = to_word(v, step);
        if (quad == 0) {
            float s = 0.0f;
            UNROLL for (int i = 0; i < 8; ++i) s += squares[c * 8 + i];
            hd[at] = step;
            hs[at] = s;
        }
    }
    FENCE;
}

// a layer's output o (32 values of block j in local memory) goes to all four streams
inline void add_to_streams(int lane, int t, int j, local const float4* o, global const float* inject, global float* S, global const float* nw,
                           global uint* hq, global float* hd, global float* hs, local float* big, local float* squares) {
    float4 x = 0.0f;
    if (lane < 32) {
        const int c = lane / 8, quad = lane % 8;
        global float* s = S + (t * 4 + c) * N_EMBD + j * 32 + quad * 4;
        x = vload4(0, s) + o[quad] * inject[t * 4 + c];
        vstore4(x, 0, s);
    }
    keep_streams(lane, t, j, x, nw, hq, hd, hs, big, squares);
}

// CPU prefix supplied all four residual streams. Build the suffix's input in the same order as add_to_streams.
KERNEL resume_streams(global const float* S, global const float* nw, global uint* hq, global float* hd, global float* hs) {
    const int lane = get_local_id(0), j = get_group_id(0) % 64, t = get_group_id(0) / 64;
    local float big[32], squares[32];
    float4 x = 0.0f;
    if (lane < 32) x = vload4(0, S + (t * 4 + lane / 8) * N_EMBD + j * 32 + lane % 8 * 4);
    keep_streams(lane, t, j, x, nw, hq, hd, hs, big, squares);
}

// the start: all four streams hold the token's embedding. Workgroups: 64 blocks x T
KERNEL begin(global const float* embedding, global float* S, global const float* nw, global uint* hq, global float* hd, global float* hs) {
    const int lane = get_local_id(0), j = get_group_id(0) % 64, t = get_group_id(0) / 64;
    local float big[32], squares[32];
    float4 x = 0.0f;
    if (lane < 32) {
        x = vload4(0, embedding + t * N_EMBD + j * 32 + lane % 8 * 4);
        vstore4(x, 0, S + (t * 4 + lane / 8) * N_EMBD + j * 32 + lane % 8 * 4);
    }
    keep_streams(lane, t, j, x, nw, hq, hd, hs, big, squares);
}

// First half of a mix: 8,192 inputs to at most 288 rows. Few rows and many inputs, so the inputs are shared among 16 workgroups, whose sums
// stay apart: [T][16][288]. Workgroups: strips of 32 rows x 16
KERNEL down(weights w, int at, global const uint* hq, global const float* hd, global float* parts) {
    const int lane = get_local_id(0), quad = lane % 8, part = get_group_id(0) % 16, strip = get_group_id(0) / 16;
    local float4 shares[T * 64];
    float4 acc[T];
    EACH_TOKEN acc[t] = 0.0f;
    LOOP for (int i = 0; i < 2; ++i) {
        const int k = part * 16 + lane / 8 + i * 8;
        float d[T];
        EACH_TOKEN d[t] = hd[t * 256 + k];
        tile8(w, at + (strip * 256 + k) * TILE8, quad, (global const uint4*) hq + k * 2, 512, d, acc);
    }
    EACH_TOKEN shares[t * 64 + lane] = acc[t];
    FENCE;
    if (lane < 8) EACH_TOKEN vstore4(gather(shares + t * 64, quad), 0, parts + (t * 16 + part) * 288 + strip * 32 + quad * 4);
}

// Between the halves: norm [T][4] of the streams, the gates' 256 inputs in 8 bits, lq [T][8][8] and ld [T][8], and how much of the layer's output each
// stream gets, inject [T][4]. A workgroup takes a strip of all tokens, 8 lanes for each. Workgroups: 8 strips, and one for inject
KERNEL gates(global const float* parts, global const float* hs, global float* norm, global uint* lq, global float* ld, global float* inject) {
    const int lane = get_local_id(0), quad = lane % 8, t = lane / 8, strip = get_group_id(0);
    local float f[T * 4], big[T * 8];
    if (lane < T * 4) { // a stream of a token each
        float4 sum = 0.0f;
        UNROLL for (int i = 0; i < 16; ++i) sum += vload4(i, hs + lane * 64);
        f[lane] = 1.0f / sqrt((sum.x + sum.y + sum.z + sum.w) / N_EMBD + EPS);
    }
    FENCE;
    if (strip == 0 && lane < T) vstore4(vload4(lane, f), lane, norm);
    float4 v = 0.0f;
    if (t < T) {
        const float4 one = vload4(t, f);
        global const float* from = parts + t * 16 * 288 + strip * 32 + quad * 4;
        UNROLL for (int p = 0; p < 16; ++p) v += vload4(0, from + p * 288) * (p < 4 ? one.x : p < 8 ? one.y : p < 12 ? one.z : one.w);
        if (strip == 8) {
            if (quad == 0) vstore4(2.0f * sigmoid4(v * 0.25f), t, inject);
        } else {
            v = silu4(v * 0.25f);
            big[lane] = largest(v);
        }
    }
    FENCE;
    if (strip < 8 && t < T) {
        const float step = step_of(big + t * 8);
        lq[t * 64 + strip * 8 + quad] = to_word(v, step);
        if (quad == 0) ld[t * 8 + strip] = step;
    }
}

// Second half: the mix of the streams that a layer reads. x: [T][N_EMBD], xq, xd, xs: in 8 bits, steps, step * sum. Workgroups: 64 blocks
WIDE_KERNEL up(weights w, int at, global const float* norm, global const uint* lq, global const float* ld, global const float* S, global const float* nw,
          global float* x, global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), quad = lane % 8, j = get_group_id(0), k = lane / 8 % 8; // k: the lane's tile, 32 of the 256 inputs
    local float4 shares[4 * T * 64];
    local float big[64], sums[64];
    float d[T];
    EACH_TOKEN d[t] = ld[t * 8 + k];
    // after a product each lane takes 4 values of one token
    const int mine = lane / 8, on = mine < T;
    float4 y = 0.0f;
    LOOP for (int c = lane / 64; c < 4; c += 2) { // a wave takes two of the streams
        float4 acc[T];
        EACH_TOKEN acc[t] = 0.0f;
        tile8(w, at + ((c * 64 + j) * 8 + k) * TILE8, quad, (global const uint4*) lq + k * 2, 16, d, acc);
        EACH_TOKEN shares[(c * T + t) * 64 + lane % 64] = acc[t];
    }
    FENCE;
    if (on) UNROLL for (int c = 0; c < 4; ++c) {
        const int i = c * N_EMBD + j * 32 + quad * 4;
        y += vload4(0, S + mine * 4 * N_EMBD + i) * vload4(0, nw + i) * (norm[mine * 4 + c] * 0.25f) *
             sigmoid4(gather(shares + (c * T + mine) * 64, quad));
    }
    if (on) {
        vstore4(y, 0, x + mine * N_EMBD + j * 32 + quad * 4);
        big[lane] = largest(y);
    }
    FENCE;
    float step = 0.0f;
    if (on) {
        step = step_of(big + mine * 8);
        const uint word = to_word(y, step);
        xq[(mine * 64 + j) * 8 + quad] = word;
        sums[lane] = sum_of(word);
    }
    FENCE;
    if (on && quad == 0) {
        float s = 0.0f;
        UNROLL for (int i = 0; i < 8; ++i) s += sums[lane + i];
        xd[mine * 64 + j] = step;
        xs[mine * 64 + j] = s * step;
    }
}

// 2,048 inputs in 8 bits times a strip of 32 rows. The caller gathers each token from shares.
inline void product(weights w, int at, int strip, global const uint* xq, global const float* xd, local float4* shares, float4* o) {
    const int lane = get_local_id(0), quad = lane % 8;
    EACH_TOKEN o[t] = 0.0f;
    LOOP for (int i = 0; i < 8; ++i) {
        const int k = lane / 8 + i * 8;
        float d[T];
        EACH_TOKEN d[t] = xd[t * 64 + k];
        DENSE_TILE(w, at, strip * 64 + k, quad, (global const uint4*) xq + k * 2, 128, d, o);
    }
    EACH_TOKEN shares[t * 64 + lane] = o[t];
    FENCE;
}

// ---- DeltaNet layers
//
// S_t = a_t S_(t-1) + d_t k_t for every row of a head's 128 x 128 state. A step leaves the state as it was and keeps a, d and k, because its last
// tokens may be wrong guesses.
//
// A token's result must not depend on how the tokens are grouped into steps, to the last bit. So the state in memory is always that of a multiple of
// GRID tokens, counted from where the GPU began. Token p is computed from the state at base_of(p), 0 to 2 GRID - 1 tokens back, and from the k, d and a
// of the tokens in between, always in the same order. A step moves on by at most MOST <= GRID tokens. So at most one block of updates goes into the
// memory (FOLD), and at most one more into the registers, for those tokens of the step that lie behind the next boundary. All of these are older than
// the step: no guesses.

// queries, keys and values after their convolution y [T][CONV], gates z [T][4096], ba [T][64]. ring: [RING][CONV], the products of earlier tokens.
// Workgroups: 256 + 128 + 2 strips
KERNEL qkv(weights w, int at_qkv, int at_gate, int at_ba, global const uint* xq, global const float* xd, global float* ring,
           global const float* taps, global const int* now, global float* y, global float* z, global float* ba) {
    const int pos = POS;
    const int lane = get_local_id(0), quad = lane % 8, g = get_group_id(0);
    local float4 shares[T * 64];
    float4 o[T];
    const int strip = g < 256 ? g : g < 384 ? g - 256 : g - 384;
    product(w, g < 256 ? at_qkv : g < 384 ? at_gate : at_ba, strip, xq, xd, shares, o);
#if DENSE != 8 && T >= 4
    // Eight lanes add up one token each, instead of eight lanes all of them: half the time. The convolution needs the rows of the three tokens before.
    const int t = lane / 8, i = strip * 32 + quad * 4;
    local float4 h[(T + 3) * 8];
    const float4 v = t < T ? gather(shares + t * 64, quad) : (float4)(0);
    if (g < 256) {
        if (t < 3) h[lane] = vload4(0, ring + ((pos - 3 + t) & (RING - 1)) * CONV + i);
        if (t < T) {
            h[lane + 24] = v;
            vstore4(v, 0, ring + ((pos + t) & (RING - 1)) * CONV + i);
        }
        FENCE;
        if (t < T) {
            const float16 f = vload16(0, taps + i * 4);
            vstore4(silu4(h[lane] * f.s048c + h[lane + 8] * f.s159d + h[lane + 16] * f.s26ae + v * f.s37bf), 0, y + t * CONV + i);
        }
    } else if (t < T) {
        if (g < 384) vstore4(sigmoid4(v), 0, z + t * 4096 + i);
        else vstore4(v, 0, ba + t * 64 + i);
    }
#else
    if (lane >= 8) return;
    EACH_TOKEN o[t] = gather(shares + t * 64, quad);
    const int i = strip * 32 + quad * 4;
    if (g < 256) {
        const float16 f = vload16(0, taps + i * 4); // [channel][tap]
        float4 h[T + 3];
        UNROLL for (int m = 0; m < 3; ++m) h[m] = vload4(0, ring + ((pos - 3 + m) & (RING - 1)) * CONV + i);
        EACH_TOKEN {
            h[t + 3] = o[t];
            vstore4(o[t], 0, ring + ((pos + t) & (RING - 1)) * CONV + i);
            vstore4(silu4(h[t] * f.s048c + h[t + 1] * f.s159d + h[t + 2] * f.s26ae + h[t + 3] * f.s37bf), 0, y + t * CONV + i);
        }
    } else if (g < 384) {
        EACH_TOKEN vstore4(sigmoid4(o[t]), 0, z + t * 4096 + i);
    } else {
        EACH_TOKEN vstore4(o[t], 0, ba + t * 64 + i);
    }
#endif
}

#ifdef BETA_ALPHA
// ba alone, where its matrix has other bits than the two large ones. Then qkv leaves out its last 2 workgroups, and these take their place.
KERNEL beta_alpha(weights w, int at, global const uint* xq, global const float* xd, global float* ba) {
    const int lane = get_local_id(0), quad = lane % 8, strip = get_group_id(0);
    local float4 shares[T * 64];
    float4 o[T];
    product(w, at, strip, xq, xd, shares, o);
    if (lane >= 8) return;
    EACH_TOKEN vstore4(gather(shares + t * 64, quad), 0, ba + t * 64 + strip * 32 + quad * 4);
}
#endif

#define GRID 8 // tokens from one state in memory to the next
// What a step needs of earlier tokens is kept by position in rings of HIST: from 3 GRID - 1 tokens before its first one to its last one, 30 at most.
#define HIST 32
#define SLOT(p) ((p) & (HIST - 1))
#define KEYS (2 * GRID - 1 + MOST) // from a token's base to the end of the step
#if GRID != 8 || MOST > GRID || 3 * GRID - 1 + MOST > HIST
#error units, recur and settle are written for blocks of 8 tokens and steps of up to 7: look at HIST and the vectors in recur
#endif
// per state and token t: 0: the product of all a since the base, 1: beta, 2: k_t * q_t, and for each token m since the base, by its slot in the rings:
// a_(m+1) .. a_t times k_m * k_t, from 4 on, and times k_m * q_t, from 4 + HIST on; zero in the other slots
#define TERMS (4 + 2 * HIST)
inline int base_of(int p) { return max(p / GRID - 1, 0) * GRID; }

// Unit queries q [T][16][128] and keys ks [HIST][16][128], every state's a in as [32][HIST], and what recur multiplies with: co [32][MOST][TERMS].
// Workgroups: 16 heads
KERNEL units(global const float* y, global const int* now, global const float* ba, global const float* bias, global const float* rate,
             global float* q, global float* ks, global float* as, global float* co) {
    const int lane = get_local_id(0), head = get_group_id(0), first = FIRST, base = base_of(first);
    local float2 keys[KEYS * 64]; // from `base` on
    local float fade[HIST * 2], beta[T * 2], part[64 * 64];
    float2 a[T], b[T];
    LOOP for (int p = base; p < first; ++p) keys[(p - base) * 64 + lane] = vload2(lane, ks + (SLOT(p) * 16 + head) * 128);
    fade[lane] = as[(lane / HIST * 16 + head) * HIST + lane % HIST];
    FENCE;
    EACH_TOKEN {
        a[t] = vload2(0, y + t * CONV + head * 128 + lane * 2);
        b[t] = vload2(0, y + t * CONV + 2048 + head * 128 + lane * 2);
        a[t] *= 1.0f / sqrt(sub_group_reduce_add(dot(a[t], a[t])) + EPS);
        b[t] *= 1.0f / sqrt(sub_group_reduce_add(dot(b[t], b[t])) + EPS);
        vstore2(a[t], 0, q + (t * 16 + head) * 128 + lane * 2);
        vstore2(b[t], 0, ks + (SLOT(first + t) * 16 + head) * 128 + lane * 2);
        keys[(first - base + t) * 64 + lane] = b[t];
    }
    if (lane < T * 2) {
        const int t = lane / 2, h = lane % 2 * 16 + head;
        const float e = ba[t * 64 + 32 + h] + bias[h], x = exp((e > 20.0f ? e : log1p(exp(e))) * rate[h]);
        beta[lane] = 1.0f / (1.0f + exp(-ba[t * 64 + h]));
        fade[lane % 2 * HIST + SLOT(first + t)] = x;
        as[h * HIST + SLOT(first + t)] = x;
    }
    FENCE;
    UNROLL for (int two = 0; two < T; two += 2) { // two tokens at a time: 16 lanes add up a token's products with k_t, 16 those with q_t
        UNROLL for (int t = two; t < min(two + 2, T); ++t) {
            const int from = base_of(first + t);
            LOOP for (int m = from; m <= first + t; ++m) {
                const float2 k = keys[(m - base) * 64 + lane];
                part[((t - two) * 32 + m - from) * 64 + lane] = dot(k, b[t]);
                part[((t - two) * 32 + 16 + m - from) * 64 + lane] = dot(k, a[t]);
            }
        }
        FENCE;
        const int t = two + lane / 32, with_query = lane % 32 / 16, p = first + t, from = base_of(p), m = from + lane % 16; // m: the lane's token, if there is one
        if (t < T) {
            float sum = 0.0f;
            if (m <= p) UNROLL for (int i = 0; i < 64; ++i) sum += part[lane * 64 + i];
            UNROLL for (int s = 0; s < 2; ++s) {
                global float* c = co + ((s * 16 + head) * MOST + t) * TERMS;
                float keep = 1.0f;
                LOOP for (int i = m + 1; i <= p; ++i) keep *= fade[s * HIST + SLOT(i)];
                c[4 + with_query * HIST + SLOT(m)] = m < p ? sum * keep : 0.0f;
                c[4 + with_query * HIST + SLOT(m + 16)] = 0.0f;
                if (with_query && m == p) c[2] = sum;
                if (!with_query && m == from) {
                    c[0] = keep * fade[s * HIST + SLOT(from)];
                    c[1] = beta[t * 2 + s];
                }
            }
        }
        FENCE;
    }
}

// a row of the state after a block of tokens. k: their keys [GRID][32]; f: d times all a after them; keep: all their a
inline float4 after_block(float4 x, local const float4* k, float8 f, float keep) { // not fma(): the program then took up to three times as long
    x *= keep;
    x += k[0] * f.s0;
    x += k[32] * f.s1;
    x += k[64] * f.s2;
    x += k[96] * f.s3;
    x += k[128] * f.s4;
    x += k[160] * f.s5;
    x += k[192] * f.s6;
    x += k[224] * f.s7;
    return x;
}
inline float8 block_of(global const float* d, global const float* a, int slot, float* keep) {
    float8 f = vload8(0, d + slot);
    const float8 b = vload8(0, a + slot);
    float k = b.s7;
    f.s6 *= k; k *= b.s6;
    f.s5 *= k; k *= b.s5;
    f.s4 *= k; k *= b.s4;
    f.s3 *= k; k *= b.s3;
    f.s2 *= k; k *= b.s2;
    f.s1 *= k; k *= b.s1;
    f.s0 *= k; k *= b.s0;
    *keep = k;
    return f;
}

// The recurrence, for 32 of the 128 rows of one of 32 states. Two lanes share a row. ds: d, [32][128][HIST]. The output, times its norm's weights and
// its gate, goes to oq [T][128][8], od; os holds the sum of the squares before that. Workgroups: 128
// The keys and queries fill the local memory, and what is left of it decides how many workgroups run side by side: it is used again for what comes later.
KERNEL recur(global float* state, global const int* now, global const float* ks, global float* ds, global const float* as, global const float* co,
             global const float* q, global const float* y, global const float* z, global const float* nw, global uint* oq, global float* od, global float* os) {
    const int lane = get_local_id(0), g = get_group_id(0), h = g / 4, head = h % 16, j = g % 4 * 32 + lane % 32, side = lane / 32;
    const int first = FIRST, base = base_of(first), fold = FOLD;
    const int ahead = T > 1 && base_of(first + T - 1) > base;
    const int turn = ahead ? base + 2 * GRID - first : T; // from this token on the next base counts
    local float4 kl[T * 32], ql[T * 32], folded[GRID * 32 * (T > 1 ? 2 : 1)]; // folded: the keys to fold in, and those of the block ahead
    local float *shares = (local float*) kl, *big = shares + T * 64, *terms = (local float*) ql; // later
    if (lane < 32) {
        EACH_TOKEN {
            kl[t * 32 + lane] = vload4(lane, ks + (SLOT(first + t) * 16 + head) * 128);
            ql[t * 32 + lane] = vload4(lane, q + (t * 16 + head) * 128);
        }
        if (fold) UNROLL for (int p = 0; p < GRID; ++p) folded[p * 32 + lane] = vload4(lane, ks + (SLOT(base - GRID + p) * 16 + head) * 128);
        if (T > 1 && ahead) UNROLL for (int p = 0; p < GRID; ++p) folded[(GRID + p) * 32 + lane] = vload4(lane, ks + (SLOT(base + p) * 16 + head) * 128);
    }
    FENCE;
    float sk[T], sq[T]; // the row of the state at the token's base times k_t and q_t
    EACH_TOKEN sk[t] = sq[t] = 0.0f;
    global float *s = state + (h * 128 + j) * 128 + side * 64, *row = ds + (h * 128 + j) * HIST;
    local const float4 *keys = kl + side * 16, *queries = ql + side * 16, *updates = folded + side * 16;
#define SUMS(from) EACH_TOKEN { \
        const float4 mine = from; \
        sk[t] += dot(mine, keys[t * 32 + i]); \
        sq[t] += dot(mine, queries[t * 32 + i]); \
    }
    if (!fold && !ahead) {
        LOOP for (int i = 0; i < 16; ++i) {
            const float4 x = vload4(i, s);
            SUMS(x)
        }
    } else if (!ahead) {
        float keep;
        const float8 f = block_of(row, as + h * HIST, SLOT(base - GRID), &keep);
        LOOP for (int i = 0; i < 16; ++i) {
            const float4 x = after_block(vload4(i, s), updates + i, f, keep);
            vstore4(x, i, s);
            SUMS(x)
        }
    } else if (T > 1) {
        float keep = 1.0f, keep2;
        const float8 f2 = block_of(row, as + h * HIST, SLOT(base), &keep2);
        float8 f = 0.0f;
        if (fold) f = block_of(row, as + h * HIST, SLOT(base - GRID), &keep);
        LOOP for (int i = 0; i < 16; ++i) {
            float4 x = vload4(i, s);
            if (fold) {
                x = after_block(x, updates + i, f, keep);
                vstore4(x, i, s);
            }
            const float4 next = after_block(x, updates + GRID * 32 + i, f2, keep2);
            SUMS(t < turn ? x : next)
        }
    }
#undef SUMS
    FENCE;
    LOOP for (int i = lane; i < T * TERMS / 4; i += 64) vstore4(vload4(i, co + h * MOST * TERMS), i, terms);
    if (side) EACH_TOKEN {
        shares[t * 64 + lane - 32] = sk[t];
        shares[t * 64 + lane] = sq[t];
    }
    FENCE;
    float o[T];
    EACH_TOKEN o[t] = 0.0f;
    if (!side) {
        local float* d = (local float*) folded + lane * HIST; // of the earlier tokens, by slot
        UNROLL for (int i = 0; i < HIST / 4; ++i) vstore4(vload4(i, row), i, d);
        EACH_TOKEN {
            local const float* c = terms + t * TERMS;
            float u = c[0] * (sk[t] + shares[t * 64 + lane]), v = c[0] * (sq[t] + shares[t * 64 + lane + 32]);
            UNROLL for (int i = 0; i < HIST / 4; ++i) {
                const float4 before = vload4(i, d);
                u += dot(vload4(1 + i, c), before);
                v += dot(vload4(1 + HIST / 4 + i, c), before);
            }
            const float x = (y[t * CONV + 4096 + h * 128 + j] - u) * c[1];
            o[t] = (x * c[2] + v) * 0.08838834764f; // 1 / sqrt(128)
            d[SLOT(first + t)] = x;
            row[SLOT(first + t)] = x;
        }
    }
    FENCE;
    if (!side) EACH_TOKEN { // all tokens side by side, 8 lanes for each
        shares[t * 32 + lane] = o[t] * nw[j] * z[t * 4096 + h * 128 + j];
        shares[(T + t) * 32 + lane] = o[t] * o[t];
    }
    FENCE;
    const int t = lane / 8, quad = lane % 8;
    float4 x = 0.0f;
    if (t < T) {
        x = vload4(quad, shares + t * 32);
        big[lane] = largest(x);
    }
    FENCE;
    if (t < T) {
        const float step = step_of(big + t * 8);
        const int at = t * 128 + g;
        oq[at * 8 + quad] = to_word(x, step);
        if (quad == 0) {
            float r = 0.0f;
            UNROLL for (int i = 0; i < 32; ++i) r += shares[(T + t) * 32 + i];
            od[at] = step;
            os[at] = r;
        }
    }
}

// after the last step: all updates that are not in the state yet, block by block as above, from token FOLD to FIRST. Workgroups: 32 states x 16
KERNEL settle(global float* state, global const int* now, global const float* ks, global const float* ds, global const float* as) {
    const int lane = get_local_id(0), h = get_group_id(0) / 16, j = get_group_id(0) % 16 * 8 + lane / 8, head = h % 16, end = FIRST;
    global float* s = state + (h * 128 + j) * 128 + lane % 8 * 16;
    float4 x[4];
    UNROLL for (int i = 0; i < 4; ++i) x[i] = vload4(i, s);
    LOOP for (int from = FOLD; from < end; from += GRID) {
        float keep = 1.0f, f[GRID];
        UNROLL for (int p = GRID - 1; p >= 0; --p) {
            const int on = from + p < end, at = SLOT(from + p);
            f[p] = on ? ds[(h * 128 + j) * HIST + at] * keep : 0.0f;
            keep *= on ? as[h * HIST + at] : 1.0f;
        }
        UNROLL for (int i = 0; i < 4; ++i) {
            x[i] *= keep;
            UNROLL for (int p = 0; p < GRID; ++p)
                x[i] += vload4(lane % 8 * 4 + i, ks + (SLOT(from + p) * 16 + head) * 128) * f[p];
        }
    }
    UNROLL for (int i = 0; i < 4; ++i) vstore4(x[i], i, s);
}

// The mixer's output: 4,096 to 2,048, added to the streams. norms: every 4 blocks are a head whose norm is still missing (os). Workgroups: 64 blocks
WIDE_KERNEL output(weights w, int at, global const uint* oq, global const float* od, global const float* os, int norms, global const float* inject,
              global float* S, global const float* nw, global uint* hq, global float* hd, global float* hs) {
    const int lane = get_local_id(0), quad = lane % 8, j = get_group_id(0);
    local float4 shares[T * 128], o[T * 8];
    local float big[32], squares[32];
#if DENSE == 8 // the sums in local memory, one token after the other: in registers they take 1.8 times as long from 6 tokens on
    EACH_TOKEN shares[t * 128 + lane] = 0.0f;
    LOOP for (int k = lane / 8; k < 128; k += 16) {
        const int b = at + (j * 128 + k) * TILE8;
        const float4 scale = halves(TEXEL(b + 64 + quad / 2), quad);
        LOOP for (int e = 0; e < 2; ++e) {
            const uint4 r0 = TEXEL(b + e * 32 + quad), r1 = TEXEL(b + e * 32 + 8 + quad), r2 = TEXEL(b + e * 32 + 16 + quad), r3 = TEXEL(b + e * 32 + 24 + quad);
            LOOP for (int t = 0; t < T; ++t) {
                float d = od[t * 128 + k];
                if (norms) {
                    const float4 s = vload4(t * 32 + k / 4, os);
                    d *= 1.0f / sqrt((s.x + s.y + s.z + s.w) / 128.0f + EPS);
                }
                const uint4 x = vload4((t * 128 + k) * 2 + e, oq);
                shares[t * 128 + lane] += convert_float4(dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))))) * (scale * d);
            }
        }
    }
#else
    float4 acc[T];
    EACH_TOKEN acc[t] = 0.0f;
    LOOP for (int k = lane / 8; k < 128; k += 16) {
        float d[T];
        EACH_TOKEN {
            d[t] = od[t * 128 + k];
            if (norms) {
                const float4 s = vload4(t * 32 + k / 4, os);
                d[t] *= 1.0f / sqrt((s.x + s.y + s.z + s.w) / 128.0f + EPS);
            }
        }
        DENSE_TILE(w, at, j * 128 + k, quad, (global const uint4*) oq + k * 2, 256, d, acc);
    }
    EACH_TOKEN shares[t * 128 + lane] = acc[t];
#endif
    FENCE;
    if (lane < 8) EACH_TOKEN o[t * 8 + lane] = gather_wide(shares + t * 128, quad);
    FENCE;
    EACH_TOKEN add_to_streams(lane, t, j, o + t * 8, inject, S, nw, hq, hd, hs, big, squares);
}

// ---- sparse-attention layers
//
// A token attends to the 512 blocks of 4 tokens whose index keys fit its queries best, and to the tokens after the last whole block. Up to that size it
// sees everything. The cache is that of the reader and the CPU engine: rows of 2 x 8 blocks of a scale in half precision and 32 bytes.

#define PICKS 512
#define ROW 544
#define HEAD_ROW 272
#define CHOOSES(t) ((POS + (t) + 1) / 4 > PICKS)
#define PARTS 16 // workgroups that share the rows of a token and a key/value head
#define LONGEST ((PICKS * 4 + 3 + PARTS - 1) / PARTS) // rows for each

// 4 rows of 16-bit weights times 2,048 inputs; lane 8 t has the results of token t. In the file they are bfloat16; the library keeps them in half precision.
inline float4 wide(global const half* w, global const float* x, local float4* m) {
    const int lane = get_local_id(0);
    float4 o[T];
    EACH_TOKEN o[t] = 0.0f;
    LOOP for (int i = 0; i < 8; ++i) { // 8 inputs, two rows at a time
        const int at = lane * 32 + i / 2 * 8, row = i % 2 * 2;
        const float8 r0 = vload_half8(0, w + row * N_EMBD + at), r1 = vload_half8(0, w + (row + 1) * N_EMBD + at);
        EACH_TOKEN {
            const float8 v = vload8(0, x + t * N_EMBD + at);
            const float2 y = (float2)(dot(r0.lo, v.lo) + dot(r0.hi, v.hi), dot(r1.lo, v.lo) + dot(r1.hi, v.hi));
            o[t] += row ? (float4)(0.0f, 0.0f, y) : (float4)(y, 0.0f, 0.0f);
        }
    }
    return total(o, m);
}

// What the attention layers compute from the mixed streams: queries with their gates [T][16][512]; keys and values, [T][2 x 2][256]; and in 16 bits the
// index's queries [T][512] and keys [T][128]. Workgroups: 256 + 16 + 16 strips, 128 + 32 fours of rows
KERNEL attention_in(weights w, int at_q, int at_k, int at_v, global const uint* xq, global const float* xd, global const half* wq, global const half* wk,
                    global const float* x, global float* qg, global float* kv, global float* iq, global float* ik) {
    const int lane = get_local_id(0), quad = lane % 8, g = get_group_id(0);
    local float4 shares[T * 64];
    float4 o[T];
    if (g < 288) {
        product(w, g < 256 ? at_q : g < 272 ? at_k : at_v, g < 256 ? g : g % 16, xq, xd, shares, o);
#if DENSE != 8 && T >= 5 // as in qkv
        const int t = lane / 8;
        if (t >= T) return;
        const float4 v = gather(shares + t * 64, quad);
        if (g < 256)
            vstore4(v, 0, qg + t * 8192 + g * 32 + quad * 4);
        else
            vstore4(v, 0, kv + t * 1024 + (g - 256) * 32 + quad * 4);
#else
        if (lane >= 8) return;
        EACH_TOKEN {
            o[t] = gather(shares + t * 64, quad);
            if (g < 256)
                vstore4(o[t], 0, qg + t * 8192 + g * 32 + quad * 4);
            else
                vstore4(o[t], 0, kv + t * 1024 + (g - 256) * 32 + quad * 4);
        }
#endif
    } else {
        const int row = (g - 288) * 4;
        const float4 y = wide(row < 512 ? wq + row * N_EMBD : wk + (row - 512) * N_EMBD, x, shares);
        const int t = lane / 8;
        if (lane % 8 || t >= T) return;
        if (row < 512)
            vstore4(y, 0, iq + t * 512 + row);
        else
            vstore4(y, 0, ik + t * 128 + row - 512);
    }
}

// Rotary positions: the first 64 values of a head in pairs (i, i + 32), as math/rope.h. angles: cosines [32], sines [32]. pairs: [64]. A lane holds
// 4 or 2 values.
inline float4 turn4(int lane, float4 x, global const float* angles, local float* pairs) {
    if (lane < 16) vstore4(x, lane, pairs);
    FENCE;
    if (lane < 8) x = x * vload4(lane, angles) - vload4(lane + 8, pairs) * vload4(lane + 8, angles);
    else if (lane < 16) x = vload4(lane - 8, pairs) * vload4(lane, angles) + x * vload4(lane - 8, angles);
    FENCE;
    return x;
}
inline float2 turn2(int lane, float2 x, global const float* angles, local float* pairs) {
    if (lane < 32) vstore2(x, lane, pairs);
    FENCE;
    if (lane < 16) x = x * vload2(lane, angles) - vload2(lane + 16, pairs) * vload2(lane + 16, angles);
    else if (lane < 32) x = vload2(lane - 16, pairs) * vload2(lane, angles) + x * vload2(lane - 16, angles);
    FENCE;
    return x;
}

// 256 values, 4 per lane, as 8 blocks of Q8_0
inline void keep_row(int lane, float4 x, global char* row, local float* big) {
    big[lane] = largest(x);
    FENCE;
    const float step = step_of(big + lane / 8 * 8);
    global char* block = row + lane / 8 * 34;
    vstore4(as_char4(to_word(x, step)), 0, block + 2 + lane % 8 * 4);
    if (lane % 8 == 0) vstore_half(step, 0, (global half*) block);
    FENCE;
}

// Norms and positions. q: [T][16][256]; the new rows of the cache; the index: ring [RING][128] of raw keys, pool [block][128] of finished blocks,
// iq16 [T][4][128]. angles: [T][64], block_angles: [2][64] for the blocks that end in this step. Workgroups: 16 query heads, 2 key/value heads,
// index keys, index queries
KERNEL attention_ready(global const float* qg, global const float* kv, global const float* iq, global const float* ik, global const float* q_norm,
                       global const float* k_norm, global const float* iq_norm, global const float* ik_norm, global const int* now,
                       global const float* angles, global const float* block_angles, global float* q, global char* keys, global char* values,
                       global float* ring, global half* pool, global half* iq16) {
    const int lane = get_local_id(0), g = get_group_id(0), pos = POS;
    local float pairs[64], big[64];
    if (g < 18) {
        EACH_TOKEN {
            float4 x = g < 16 ? vload4(lane, qg + t * 8192 + g * 512) : vload4(lane, kv + t * 1024 + (g - 16) * 256);
            x *= 1.0f / sqrt(sub_group_reduce_add(dot(x, x)) / 256.0f + EPS) * vload4(lane, g < 16 ? q_norm : k_norm);
            x = turn4(lane, x, angles + t * 64, pairs);
            if (g < 16) {
                vstore4(x, lane, q + (t * 16 + g) * 256);
            } else {
                const size_t at = (size_t) (pos + t) * ROW + (g - 16) * HEAD_ROW;
                keep_row(lane, x, keys + at, big);
                keep_row(lane, vload4(lane, kv + t * 1024 + 512 + (g - 16) * 256), values + at, big);
            }
        }
    } else if (g == 18) {
        float2 h[T + 3];
        UNROLL for (int m = 0; m < 3; ++m) h[m] = vload2(lane, ring + ((pos - 3 + m) & (RING - 1)) * 128);
        int done = 0;
        EACH_TOKEN {
            h[t + 3] = vload2(lane, ik + t * 128);
            vstore2(h[t + 3], lane, ring + ((pos + t) & (RING - 1)) * 128);
            if ((pos + t) % 4 == 3) {
                float2 x = (h[t] + h[t + 1] + h[t + 2] + h[t + 3]) * 0.25f;
                x *= 1.0f / sqrt(sub_group_reduce_add(dot(x, x)) / 128.0f + EPS) * vload2(lane, ik_norm);
                x = turn2(lane, x, block_angles + done++ * 64, pairs);
                vstore_half2(x, lane, pool + (size_t) ((pos + t) / 4) * 128);
            }
        }
    } else {
        EACH_TOKEN UNROLL for (int h = 0; h < 4; ++h) {
            float2 x = vload2(lane, iq + t * 512 + h * 128);
            x *= 1.0f / sqrt(sub_group_reduce_add(dot(x, x)) / 128.0f + EPS) * vload2(lane, iq_norm);
            vstore_half2(turn2(lane, x, angles + t * 64, pairs), lane, iq16 + (t * 4 + h) * 128);
        }
    }
}

// How well every block fits: [T][stride]. A lane takes a block. Workgroups: one for 64 blocks, none if all blocks are seen anyway
KERNEL score(global const half* iq16, global const half* pool, global const int* now, int stride, global float* scores) {
    const int b = get_global_id(0);
    float s[T][4];
    EACH_TOKEN UNROLL for (int h = 0; h < 4; ++h) s[t][h] = 0.0f;
    LOOP for (int i = 0; i < 16; ++i) {
        const float8 k = vload_half8(i, pool + (size_t) b * 128);
        EACH_TOKEN UNROLL for (int h = 0; h < 4; ++h) {
            const float8 q = vload_half8(i, iq16 + (t * 4 + h) * 128);
            s[t][h] += dot(k.lo, q.lo) + dot(k.hi, q.hi);
        }
    }
    EACH_TOKEN scores[t * stride + b] =
        b < (POS + t + 1) / 4 ? max(s[t][0], 0.0f) + max(s[t][1], 0.0f) + max(s[t][2], 0.0f) + max(s[t][3], 0.0f) : -1.0f;
}

// The best PICKS blocks in the order of the text, [T][PICKS]. Of equal ones the first count. Scores are not negative, so their bits sort like numbers.
// Workgroups: T
KERNEL pick(global const float* scores, global const int* now, int stride, global int* picks) {
    const int lane = get_local_id(0), t = get_group_id(0), n = (POS + t + 1) / 4;
    if (n <= PICKS) return;
    local uint count[256];
    scores += t * stride;
    picks += t * PICKS;
    const int each = (n + 255) / 256; // fours of blocks per lane
    const int from = lane * each, to = min(from + each, (n + 3) / 4);
    uint prefix = 0, mask = 0;
    int rank = PICKS;
    for (int shift = 24; shift >= 0; shift -= 8) {
        UNROLL for (int i = lane; i < 256; i += 64) count[i] = 0;
        FENCE;
        for (int i = from; i < to; ++i) {
            const uint4 v = as_uint4(vload4(i, scores)), b = (v >> shift) & 255u;
            const int4 on = (v & mask) == prefix && v < 0x80000000u;
            if (on.x) atomic_inc(count + b.x);
            if (on.y) atomic_inc(count + b.y);
            if (on.z) atomic_inc(count + b.z);
            if (on.w) atomic_inc(count + b.w);
        }
        FENCE;
        int above = 0, bucket = 0;
        for (int i = 255; i >= 0; --i) {
            const int c = count[i];
            if (above + c >= rank) {
                bucket = i;
                break;
            }
            above += c;
        }
        rank -= above;
        prefix |= (uint) bucket << shift;
        mask |= 255u << shift;
        FENCE;
    }
    // all that are better than `prefix`, and the first `rank` that equal it
    int better = 0, equal = 0;
    for (int i = from; i < to; ++i) {
        const uint4 v = as_uint4(vload4(i, scores));
        const int4 a = v > prefix && v < 0x80000000u, b = v == prefix;
        better -= a.x + a.y + a.z + a.w;
        equal -= b.x + b.y + b.z + b.w;
    }
    const int equal_before = sub_group_scan_exclusive_add(equal);
    const int mine = better + clamp(rank - equal_before, 0, equal);
    int out = sub_group_scan_exclusive_add(mine), left = rank - equal_before;
    for (int i = from; i < to; ++i) {
        const uint4 v = as_uint4(vload4(i, scores));
        const int4 a = v > prefix && v < 0x80000000u, b = v == prefix;
        if (a.x || (b.x && left-- > 0)) picks[out++] = i * 4;
        if (a.y || (b.y && left-- > 0)) picks[out++] = i * 4 + 1;
        if (a.z || (b.z && left-- > 0)) picks[out++] = i * 4 + 2;
        if (a.w || (b.w && left-- > 0)) picks[out++] = i * 4 + 3;
    }
}

// rows that a token sees, and which one is its i-th
inline int seen(global const int* now, int t) {
    const int p = POS + t + 1;
    return CHOOSES(t) ? PICKS * 4 + p % 4 : p;
}
inline int row_of(global const int* now, global const int* picks, int t, int i) {
    if (!CHOOSES(t)) return i;
    return i < PICKS * 4 ? picks[t * PICKS + i / 4] * 4 + i % 4 : (POS + t + 1) / 4 * 4 + i - PICKS * 4;
}

// Queries times keys: fit [T][2][PARTS][LONGEST][8 heads], top [T][2][PARTS][8]. A lane takes a row at a time. Workgroups: T x 2 x PARTS
KERNEL attend(global const float* q, global const char* keys, global const int* picks, global const int* now, global float* fit, global float* top) {
    const int lane = get_local_id(0), g = get_group_id(0), part = g % PARTS, kv = g / PARTS % 2, t = g / PARTS / 2, m = seen(now, t);
    local float4 query[8 * 64];
    local float8 m8[64];
    UNROLL for (int h = 0; h < 8; ++h) query[lane * 8 + h] = vload4(lane, q + (t * 16 + kv * 8 + h) * 256);
    FENCE;
    float8 best = -MAXFLOAT;
    for (int i = lane; i * PARTS + part < m; i += 64) {
        global const char* row = keys + (size_t) row_of(now, picks, t, i * PARTS + part) * ROW + kv * HEAD_ROW;
        float s[8];
        UNROLL for (int h = 0; h < 8; ++h) s[h] = 0.0f;
        LOOP for (int b = 0; b < 8; ++b) {
            const float step = vload_half(0, (global const half*) (row + b * 34));
            const float16 x = convert_float16(vload16(0, row + b * 34 + 2)), y = convert_float16(vload16(0, row + b * 34 + 18));
            UNROLL for (int h = 0; h < 8; ++h) {
                local const float4* v = query + b * 64 + h;
                s[h] += step * (dot(x.s0123, v[0]) + dot(x.s4567, v[8]) + dot(x.s89ab, v[16]) + dot(x.scdef, v[24]) +
                                dot(y.s0123, v[32]) + dot(y.s4567, v[40]) + dot(y.s89ab, v[48]) + dot(y.scdef, v[56]));
            }
        }
        const float8 r = (float8)(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]) / 16.0f;
        vstore8(r, (g * LONGEST) + i, fit);
        best = fmax(best, r);
    }
    best = most8(best, m8);
    if (lane == 0) vstore8(best, g, top);
}

// The mean of the values, still in parts: sums [T][2][PARTS][8][256], shares [T][2][PARTS][8]. A lane takes 4 of the 256 values of all rows.
// Workgroups: T x 2 x PARTS
KERNEL collect(global const float* fit, global const float* top, global const char* values, global const int* picks, global const int* now,
               global float* sums, global float* shares) {
    const int lane = get_local_id(0), g = get_group_id(0), part = g % PARTS, kv = g / PARTS % 2, t = g / PARTS / 2, m = seen(now, t);
    local float8 weight[LONGEST], m8[64];
    local int rows[LONGEST];
    float8 best = vload8(g - part, top);
    UNROLL for (int i = 1; i < PARTS; ++i) best = fmax(best, vload8(g - part + i, top));
    float8 all = 0.0f;
    for (int i = lane; i * PARTS + part < m; i += 64) {
        weight[i] = exp(vload8(g * LONGEST + i, fit) - best);
        rows[i] = row_of(now, picks, t, i * PARTS + part);
        all += weight[i];
    }
    all = total8(all, m8);
    if (lane == 0) vstore8(all, g, shares);
    FENCE;
    float4 o[8];
    UNROLL for (int h = 0; h < 8; ++h) o[h] = 0.0f;
    const int block = lane / 8 * 34;
    for (int i = 0; i * PARTS + part < m; ++i) {
        global const char* row = values + (size_t) rows[i] * ROW + kv * HEAD_ROW + block;
        const float4 v = convert_float4(vload4(0, row + 2 + lane % 8 * 4)) * vload_half(0, (global const half*) row);
        const float8 e = weight[i];
        o[0] += v * e.s0;
        o[1] += v * e.s1;
        o[2] += v * e.s2;
        o[3] += v * e.s3;
        o[4] += v * e.s4;
        o[5] += v * e.s5;
        o[6] += v * e.s6;
        o[7] += v * e.s7;
    }
    UNROLL for (int h = 0; h < 8; ++h) vstore4(o[h], lane, sums + (g * 8 + h) * 256);
}

// the parts together, times the gate, in 8 bits. Workgroups: T x 16 heads
KERNEL attention_out(global const float* sums, global const float* shares, global const float* qg, global uint* oq, global float* od) {
    const int lane = get_local_id(0), h = get_group_id(0) % 16, t = get_group_id(0) / 16, first = (t * 2 + h / 8) * PARTS;
    local float big[64];
    float4 x = 0.0f;
    float all = 0.0f;
    UNROLL for (int i = 0; i < PARTS; ++i) {
        x += vload4(lane, sums + ((first + i) * 8 + h % 8) * 256);
        all += shares[(first + i) * 8 + h % 8];
    }
    x = x / all * sigmoid4(vload4(lane, qg + t * 8192 + h * 512 + 256));
    big[lane] = largest(x);
    FENCE;
    const float step = step_of(big + lane / 8 * 8);
    const int at = t * 128 + h * 8 + lane / 8;
    oq[at * 8 + lane % 8] = to_word(x, step);
    if (lane % 8 == 0) od[at] = step;
}

// ---- the n-gram layer, before layer 1

// keys [T][4][N_EMBD] and then values [T][N_EMBD] of the n-gram rows. Workgroups: 2048 + 512
KERNEL ngram_in(global const half* wk, global const half* wv, global const float* rows, global float* out) {
    const int g = get_group_id(0), lane = get_local_id(0);
    local float4 m[T * 64];
    const float4 y = wide(g < 2048 ? wk + g * 4 * N_EMBD : wv + (g - 2048) * 4 * N_EMBD, rows, m);
    if (lane % 8 == 0 && lane / 8 < T) vstore4(y, 0, out + lane / 8 * 10240 + g * 4);
}

// One gate per stream: a dot product, its signed square root, a sigmoid. gated: [T][4][N_EMBD]; ring: [RING][CONV], the inputs of the convolution.
// Workgroups: T x 4 streams
KERNEL ngram_gate(global const float* in, global const float* S, global const float* hs, global const float* key_norm, global const float* query_norm,
                  global const float* conv_norm, global const int* now, global float* ring, global float* gated) {
    const int lane = get_local_id(0), c = get_group_id(0) % 4, t = get_group_id(0) / 4, at = lane * 32;
    global const float *key = in + t * 10240 + c * N_EMBD + at, *value = in + t * 10240 + 8192 + at, *h = S + (t * 4 + c) * N_EMBD + at;
    key_norm += c * N_EMBD + at;
    query_norm += c * N_EMBD + at;
    conv_norm += c * N_EMBD + at;
    float kk = 0.0f, kh = 0.0f, vv = 0.0f;
    UNROLL for (int i = 0; i < 8; ++i) {
        const float4 k = vload4(i, key), v = vload4(i, value);
        kk += dot(k, k);
        vv += dot(v, v);
        kh += dot(k * vload4(i, key_norm), vload4(i, h) * vload4(i, query_norm));
    }
    kk = sub_group_reduce_add(kk);
    vv = sub_group_reduce_add(vv);
    kh = sub_group_reduce_add(kh);
    const float hh = sub_group_reduce_add(hs[t * 256 + c * 64 + lane]);
    const float s = kh / sqrt(kk / N_EMBD + EPS) / sqrt(hh / N_EMBD + EPS) / sqrt((float) N_EMBD);
    const float gate = 1.0f / (1.0f + exp(-sign(s) * sqrt(max(fabs(s), 1e-6f)))), f = 1.0f / sqrt(vv * gate * gate / N_EMBD + EPS);
    UNROLL for (int i = 0; i < 8; ++i) {
        const float4 v = vload4(i, value) * gate;
        vstore4(v, i, gated + (t * 4 + c) * N_EMBD + at);
        vstore4(v * f * vload4(i, conv_norm), i, ring + ((POS + t) & (RING - 1)) * CONV + c * N_EMBD + at);
    }
}

// a convolution over every third token, then all of it into the streams. taps: [4][CONV]. Workgroups: T x 64 blocks
KERNEL ngram_out(global const float* ring, global const float* taps, global const float* gated, global const int* now, global float* S,
                 global const float* nw, global uint* hq, global float* hd, global float* hs) {
    const int lane = get_local_id(0), j = get_group_id(0) % 64, t = get_group_id(0) / 64;
    local float big[32], squares[32];
    float4 x = 0.0f;
    if (lane < 32) {
        const int i = lane / 8 * N_EMBD + j * 32 + lane % 8 * 4;
        float4 a = 0.0f;
        UNROLL for (int k = 0; k < 4; ++k) a += vload4(0, ring + ((POS + t - 9 + 3 * k) & (RING - 1)) * CONV + i) * vload4(0, taps + k * CONV + i);
        global float* s = S + t * 4 * N_EMBD + i;
        x = vload4(0, s) + vload4(0, gated + t * 4 * N_EMBD + i) + silu4(a);
        vstore4(x, 0, s);
    }
    keep_streams(lane, t, j, x, nw, hq, hd, hs, big, squares);
}

// ---- experts

// the 8 best experts of a token and their weights, [T][8]. Workgroups: T
KERNEL best(global const float* scores, global int* ids, global float* share) {
    const int lane = get_local_id(0), t = get_group_id(0);
    float4 v = vload4(lane, scores + t * 256);
    float top[8], sum = 0.0f;
    UNROLL for (int e = 0; e < 8; ++e) {
        const float m = sub_group_reduce_max(max(max(v.x, v.y), max(v.z, v.w)));
        const int i = v.x == m ? 0 : v.y == m ? 1 : v.z == m ? 2 : v.w == m ? 3 : 1000;
        const int id = sub_group_reduce_min(lane * 4 + i); // the first, if two are equal
        if (id / 4 == lane) {
            if (id % 4 == 0) v.x = -MAXFLOAT;
            if (id % 4 == 1) v.y = -MAXFLOAT;
            if (id % 4 == 2) v.z = -MAXFLOAT;
            if (id % 4 == 3) v.w = -MAXFLOAT;
        }
        if (lane == 0) ids[t * 8 + e] = id;
        top[e] = e ? exp(m - top[0]) : m;
        sum += e ? top[e] : 1.0f;
    }
    if (lane == 0) UNROLL for (int e = 0; e < 8; ++e) share[t * 8 + e] = (e ? top[e] : 1.0f) / sum;
}

// 8 lanes hold gate and up of 32 inner values: their product in 8 bits is block b of eq [..][8], ed, es (step * sum). on: this lane takes part;
// several groups of 8 may do this side by side. big: [128]
inline void keep_inner(int lane, int on, float4 gate, float4 value, int b, global uint* eq, global float* ed, global float* es, local float* big) {
    float4 h = 0.0f;
    if (on) {
        h = silu4(gate) * value;
        big[lane] = largest(h);
    }
    FENCE;
    float step = 0.0f;
    if (on) {
        step = step_of(big + lane / 8 * 8);
        const uint word = to_word(h, step);
        eq[b * 8 + lane % 8] = word;
        big[64 + lane] = sum_of(word);
    }
    FENCE;
    if (on && lane % 8 == 0) {
        float s = 0.0f;
        UNROLL for (int i = 0; i < 8; ++i) s += big[64 + lane + i];
        ed[b] = step;
        es[b] = s * step;
    }
}

// Tokens of a step often use the same experts: four of them 20 different ones per layer, not 32. So the work is shared out by expert. work[0]: how many
// different ones; work[1 + u]: which; work[WHO + u MOST + t]: as which of its eight token t uses it, or -1. Workgroups: 1
#define WHO 64 // behind the numbers of at most 56 experts
#if MOST * 8 >= WHO
#error WHO
#endif
KERNEL share_out(global const int* ids, global int* work) {
    const int lane = get_local_id(0), mine = lane < T * 8 ? ids[lane] : -1;
    int first = lane < T * 8;
    LOOP for (int i = 0; i < T * 8; ++i)
        if (i < lane && ids[i] == mine) first = 0;
    // In the order of their numbers, as on the CPU: a token's experts are then added up in the same order whatever tokens share the step
    local int active[T * 8];
    if (lane < T * 8) active[lane] = first ? mine : 256;
    FENCE;
    int u = 0;
    LOOP for (int i = 0; i < T * 8; ++i) u += active[i] < mine;
    const int count = sub_group_reduce_add(first);
    if (lane == 0) work[0] = count;
    if (!first) return;
    work[1 + u] = mine;
    EACH_TOKEN {
        const int8 v = vload8(t, ids);
        int slot = -1;
        slot = v.s0 == mine ? 0 : v.s1 == mine ? 1 : v.s2 == mine ? 2 : v.s3 == mine ? 3 : v.s4 == mine ? 4 : v.s5 == mine ? 5 : v.s6 == mine ? 6
             : v.s7 == mine ? 7 : -1;
        work[WHO + u * MOST + t] = slot;
    }
    for (int t = T; t < MOST; ++t) work[WHO + u * MOST + t] = -1;
}

// A tile of an expert for all tokens that use it. k: its number in the row of tiles. block[t]: where the token's 32 inputs lie in q; -1: it does not use
// this expert. d[t], m[t]: the block's step and its step * sum, times whatever the token's result is to be multiplied with
inline void expert_tile(const int kind, weights w, int b, int k, int quad, global const uint4* q, const int* block, const float* d, const float* m, float4* acc) {
    global const uint2* words = (global const uint2*) q;
#ifdef EXPERT8
    if (kind == 8) {
        const float4 one = halves(TEXEL(b + 64 + quad / 2), quad);
        LOOP for (int p = 0; p < 4; ++p) {
            const uint4 r0 = TEXEL(b + p * 16 + quad), r1 = TEXEL(b + p * 16 + 8 + quad);
            EACH_TOKEN if (block[t] >= 0) {
                const uint2 x = words[block[t] * 4 + p];
                acc[t] += convert_float4(dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))) * (one * d[t]);
            }
        }
        return;
    }
#endif
    const uint4 five = kind == 5 ? TEXEL(b + 40 + quad) : (uint4)(0);
    const half8 z = kind == 6 ? (half8)(0.0h) : as_half8(TEXEL(b + 32 + quad));
    LOOP for (int p = 0; p < 4; ++p) { // two words of the rows at a time: all eight need too many registers
        const uint4 y = TEXEL(b + p * 8 + quad);
        uint4 r0 = y & LOW, r1 = (y >> 4) & LOW;
        float4 scale;
        if (kind == 6) {
            const uint4 h = TEXEL(b + 32 + p / 2 * 8 + quad) >> (p % 2 * 4);
            r0 = six(r0, h);
            r1 = six(r1, h >> 2);
            scale = halves(TEXEL(b + 48 + p / 2 * 4 + quad / 2), quad);
        } else {
            if (kind == 5) {
                r0 |= ((five >> (2 * p)) & 0x01010101u) << 4;
                r1 |= ((five >> (2 * p + 1)) & 0x01010101u) << 4;
            }
            scale = convert_float4(z.even);
        }
        EACH_TOKEN if (block[t] >= 0) {
            const uint2 x = words[block[t] * 4 + p];
            acc[t] += convert_float4(dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))) * (scale * d[t]);
        }
    }
    if (kind == 6) return;
    const float4 least = convert_float4(z.odd);
    EACH_TOKEN if (block[t] >= 0) acc[t] += least * m[t];
}

// 2 and 3 bits
inline void expert_tile_small(const int kind, weights w, int b, int k, int quad, global const uint4* q, const int* block, const float* d, const float* m, float4* acc) {
    float4 step = 0.0f, low = 0.0f;
    uint4 minus = 0;
    if (kind == 3) {
        minus = TEXEL(b + 16 + quad);
    } else { // what the scales and the minimums of 256 inputs are multiplied with
        const int first = b + (quad / 2 - k % 8) * TILE2 + 20;
        step = halves(TEXEL(first), quad);
        low = halves(TEXEL(first + 4 * TILE2), quad);
    }
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 y = TEXEL(b + e * 8 + quad);
        uint4 r0 = y & TWO, r1 = (y >> 2) & TWO, r2 = (y >> 4) & TWO, r3 = (y >> 6) & TWO;
        float4 scale, least = 0.0f;
        if (kind == 3) {
            const uint4 n0 = (minus >> (4 * e)) & ONES, n1 = (minus >> (4 * e + 1)) & ONES, n2 = (minus >> (4 * e + 2)) & ONES,
                        n3 = (minus >> (4 * e + 3)) & ONES;
            r0 |= (n0 << 8) - (n0 << 2); /* -4 in these bytes */
            r1 |= (n1 << 8) - (n1 << 2);
            r2 |= (n2 << 8) - (n2 << 2);
            r3 |= (n3 << 8) - (n3 << 2);
            scale = halves(TEXEL(b + 24 + e * 4 + quad / 2), quad);
        } else {
            const uint4 z = TEXEL(b + 16 + e * 2 + quad / 4);
            const uint2 z2 = quad & 2 ? z.hi : z.lo;
            const uchar4 c = as_uchar4(quad & 1 ? z2.y : z2.x);
            scale = step * convert_float4(c & (uchar4)(15));
            least = low * convert_float4(c >> (uchar4)(4));
        }
        EACH_TOKEN if (block[t] >= 0) {
            const uint4 x = q[block[t] * 2 + e];
            float4 v = convert_float4(dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))))) * scale;
            if (kind == 2) {
                int sum = dot_acc_sat_4x8packed_ss_int(x.x, ONES, 0);
                sum = dot_acc_sat_4x8packed_ss_int(x.y, ONES, sum);
                sum = dot_acc_sat_4x8packed_ss_int(x.z, ONES, sum);
                sum = dot_acc_sat_4x8packed_ss_int(x.w, ONES, sum);
                v += least * (float) sum;
            }
            acc[t] += v * d[t];
        }
    }
}

// Q4_0
inline void expert_tile40(weights w, int b, int scales, int quad, global const uint4* q, const int* block, const float* d, float4* acc) {
    global const uint2* words = (global const uint2*) q;
    const float4 scale = A_SIXTEENTH(scales);
    LOOP for (int p = 0; p < 4; ++p) {
        SIXTEEN_TIMES(TEXEL(b + p * 8 + quad), r0, r1)
        EACH_TOKEN if (block[t] >= 0) {
            const uint2 x = words[block[t] * 4 + p];
            acc[t] += convert_float4(dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))) * (scale * d[t]);
        }
    }
}

#define UP_TILE_2 expert_tile_small
#define UP_TILE_3 expert_tile_small
#define UP_TILE_4 expert_tile
#define UP_TILE_40(kind, w, b, k, quad, q, block, d, m, acc) expert_tile40(w, NUMBERS40(b, k), SCALES40(b, k), quad, q, block, d, acc)
#define UP_TILE_41(kind, w, b, k, quad, q, block, d, m, acc) expert_tile40(w, NUMBERS41(b, k), SCALES41(b, k), quad, q, block, d, acc)
#define UP_TILE_5 expert_tile
#define UP_TILE_6 expert_tile
#define UP_TILE_8 expert_tile
// Gate and up of the shared expert, which every token uses; it has the format of the matrices outside the experts
#if DENSE == 8
// one token after the other, with their sums in local memory: otherwise this rare part takes the registers that the others need, and from 5 tokens on the
// whole program is 1.4 times as slow. With 4 bits it is the other way round.
#define SHARED_SIDES \
        UNROLL for (int t = 0; t < 2 * T; ++t) shares[t * 64 + lane] = 0.0f; \
        LOOP for (int side = 0; side < 2; ++side) \
            LOOP for (int k = lane / 8; k < 64; k += 8) \
                shared_tile(w, (side ? shared_up : shared_gate) + (strip * 64 + k) * TILE8, quad, (global const uint4*) xq + k * 2, xd + k, \
                            shares + side * T * 64 + lane);
inline void shared_tile(weights w, int b, int quad, global const uint4* in, global const float* d, local float4* to) {
    const float4 scale = halves(TEXEL(b + 64 + quad / 2), quad);
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 r0 = TEXEL(b + e * 32 + quad), r1 = TEXEL(b + e * 32 + 8 + quad), r2 = TEXEL(b + e * 32 + 16 + quad), r3 = TEXEL(b + e * 32 + 24 + quad);
        LOOP for (int t = 0; t < T; ++t) {
            const uint4 x = in[t * 128 + e];
            to[t * 64] += convert_float4(dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))))) * (scale * d[t * 64]);
        }
    }
}
#else
#define SHARED_SIDES \
        LOOP for (int side = 0; side < 2; ++side) { \
            float4 a[T]; \
            EACH_TOKEN a[t] = 0.0f; \
            LOOP for (int k = lane / 8; k < 64; k += 8) { \
                float d[T]; \
                EACH_TOKEN d[t] = xd[t * 64 + k]; \
                DENSE_TILE(w, (side ? shared_up : shared_gate), strip * 64 + k, quad, (global const uint4*) xq + k * 2, 128, d, a); \
            } \
            EACH_TOKEN shares[(side * T + t) * 64 + lane] = a[t]; \
        }
#endif

// gate or up of an expert, KIND bits
#define UP_SIDE(KIND, side, at) { \
        const int first = (work[1 + u] * 16 + strip) * 64; \
        float4 a[T]; \
        EACH_TOKEN a[t] = 0.0f; \
        LOOP for (int k = lane / 8; k < 64; k += 8) { \
            int block[T]; \
            float d[T], m[T]; \
            EACH_TOKEN { \
                block[t] = work[WHO + u * MOST + t] < 0 ? -1 : t * 64 + k; \
                d[t] = xd[t * 64 + k]; \
                m[t] = xs[t * 64 + k]; \
            } \
            UP_TILE_##KIND(KIND, w, at + (first + k) * TILE##KIND, k, quad, (global const uint4*) xq, block, d, m, a); \
        } \
        EACH_TOKEN shares[((side) * T + t) * 64 + lane] = a[t]; \
    }
#define EXPERT_UP(KIND) /* one after the other: together they need more registers */ \
    MAKE_EXPERT_UP(expert_up_##KIND##_##KIND, LOOP for (int side = 0; side < 2; ++side) UP_SIDE(KIND, side, (side ? at_up : at_gate)))
#define EXPERT_UP_MIXED(GATE, UP) MAKE_EXPERT_UP(expert_up_##GATE##_##UP, UP_SIDE(GATE, 0, at_gate) UP_SIDE(UP, 1, at_up))

#define MAKE_EXPERT_UP(name, PRODUCTS) \
    /* First half. The shared expert, which every token uses, is one more behind the last one: among so many workgroups it takes no time of its own. */ \
    /* Workgroups: (as many experts as T tokens can use + 1) x 16 strips; those behind the shared one have nothing to do. Results: [T][9][16 blocks] */ \
    KERNEL name(weights w, int at_gate, int at_up, int shared_gate, int shared_up, global const uint* xq, global const float* xd, global const float* xs, \
                global const int* work, global uint* eq, global float* ed, global float* es) { \
        const int lane = get_local_id(0), quad = lane % 8, g = get_group_id(0), strip = g % 16, u = g / 16, mine = lane / 8, count = work[0]; \
        if (u > count) return; \
        local float4 shares[2 * T * 64]; \
        local float big[128]; \
        if (u == count) { \
            SHARED_SIDES \
        } else { \
            PRODUCTS \
        } \
        FENCE; \
        const int own = mine >= T ? -1 : u == count ? 8 : work[WHO + u * MOST + mine]; \
        float4 x = 0.0f, y = 0.0f; \
        if (own >= 0) { \
            x = gather(shares + mine * 64, quad); \
            y = gather(shares + (T + mine) * 64, quad); \
        } \
        keep_inner(lane, own >= 0, x, y, (mine * 9 + own) * 16 + strip, eq, ed, es, big); \
    }

// The scores of all 256 experts, 4 per workgroup, with the weight of the shared expert in the last one. Workgroups: 64 + 1
#ifdef ROUTER16
#define ROUTER ushort
#define ROUTER_AT(p) as_float4(convert_uint4(vload4(0, p)) << 16)
#else
#define ROUTER float
#define ROUTER_AT(p) vload4(0, p)
#endif
KERNEL route(global const ROUTER* router, global const float* shared, global const float* x, global float* scores, global float* shared_weight) {
    const int lane = get_local_id(0), g = get_group_id(0);
    local float4 shares[T * 64];
    float4 o[T];
    EACH_TOKEN o[t] = 0.0f;
    LOOP for (int i = 0; i < 8; ++i) {
        const int at = lane * 32 + i * 4;
        float4 r[4];
        UNROLL for (int e = 0; e < 4; ++e)
            r[e] = g < 64 ? ROUTER_AT(router + (g * 4 + e) * N_EMBD + at) : e == 0 ? vload4(0, shared + at) : (float4)(0.0f);
        EACH_TOKEN {
            const float4 v = vload4(0, x + t * N_EMBD + at);
            o[t] += (float4)(dot(r[0], v), dot(r[1], v), dot(r[2], v), dot(r[3], v));
        }
    }
    const float4 y = total(o, shares);
    const int t = lane / 8;
    if (lane % 8 == 0 && t < T) {
        if (g < 64)
            vstore4(y, 0, scores + t * 256 + g * 4);
        else
            shared_weight[t] = 1.0f / (1.0f + exp(-y.x));
    }
}

// A tile of an expert in the second half, for all tokens that use it. The tokens' sums lie in local memory (to: 128 float4 apart), and the tokens are a
// loop: with the sums in registers the programs need more of those than there are from 6 tokens on, and take 4 to 15 times as long.
// slots[t]: as which of its eight token t uses the expert, or -1; k: the tile's number in the row of tiles
#define DOWN_TILE(KIND) inline void down_tile_##KIND(weights w, int tile, int k, int quad, global const int* slots, global const uint* eq, \
                                                     global const float* ed, global const float* es, global const float* share, local float4* to)
#define EACH_USE LOOP for (int t = 0; t < T; ++t) if (slots[t] >= 0)
#define THIS_USE const int slot = slots[t], b = (t * 9 + slot) * 16 + k; const float part = share[t * 8 + slot];
#define ALL_FOUR(r0, r1, r2, r3) convert_float4(dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0))))))

DOWN_TILE(2) {
    const int first = tile + (quad / 2 - k % 8) * TILE2 + 20; // what the scales and the minimums of 256 inputs are multiplied with
    const float4 step = halves(TEXEL(first), quad), low = halves(TEXEL(first + 4 * TILE2), quad);
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 y = TEXEL(tile + e * 8 + quad), z = TEXEL(tile + 16 + e * 2 + quad / 4);
        const uint4 r0 = y & TWO, r1 = (y >> 2) & TWO, r2 = (y >> 4) & TWO, r3 = (y >> 6) & TWO;
        const uint2 z2 = quad & 2 ? z.hi : z.lo;
        const uchar4 c = as_uchar4(quad & 1 ? z2.y : z2.x);
        const float4 scale = step * convert_float4(c & (uchar4)(15)), least = low * convert_float4(c >> (uchar4)(4));
        EACH_USE {
            THIS_USE
            const uint4 x = vload4(b * 2 + e, eq);
            int sum = dot_acc_sat_4x8packed_ss_int(x.x, ONES, 0);
            sum = dot_acc_sat_4x8packed_ss_int(x.y, ONES, sum);
            sum = dot_acc_sat_4x8packed_ss_int(x.z, ONES, sum);
            sum = dot_acc_sat_4x8packed_ss_int(x.w, ONES, sum);
            to[t * 128] += (ALL_FOUR(r0, r1, r2, r3) * scale + least * (float) sum) * (ed[b] * part);
        }
    }
}

DOWN_TILE(3) {
    const uint4 minus = TEXEL(tile + 16 + quad);
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 y = TEXEL(tile + e * 8 + quad), n = minus >> (4 * e);
        const uint4 n0 = n & ONES, n1 = (n >> 1) & ONES, n2 = (n >> 2) & ONES, n3 = (n >> 3) & ONES;
        const uint4 r0 = (y & TWO) | ((n0 << 8) - (n0 << 2)), r1 = ((y >> 2) & TWO) | ((n1 << 8) - (n1 << 2)), // -4 in these bytes
                    r2 = ((y >> 4) & TWO) | ((n2 << 8) - (n2 << 2)), r3 = ((y >> 6) & TWO) | ((n3 << 8) - (n3 << 2));
        const float4 scale = halves(TEXEL(tile + 24 + e * 4 + quad / 2), quad);
        EACH_USE {
            THIS_USE
            const uint4 x = vload4(b * 2 + e, eq);
            to[t * 128] += ALL_FOUR(r0, r1, r2, r3) * (scale * (ed[b] * part));
        }
    }
}

// 4 bits, and 5: there FIFTH(p) is the fifth bit of the p-th word's numbers
#define DOWN_TILE_WHOLE(FIFTH) \
    const half8 z = as_half8(TEXEL(tile + 32 + quad)); \
    const float4 scale = convert_float4(z.even), least = convert_float4(z.odd); \
    const uint4 y0 = TEXEL(tile + quad), y1 = TEXEL(tile + 8 + quad), y2 = TEXEL(tile + 16 + quad), y3 = TEXEL(tile + 24 + quad); \
    EACH_USE { \
        THIS_USE \
        const uint8 x = vload8(b, eq); \
        int4 r = dot4((y0 >> 4) & LOW FIFTH(1), x.s1, dot4(y0 & LOW FIFTH(0), x.s0, (int4)(0))); \
        r = dot4((y1 >> 4) & LOW FIFTH(3), x.s3, dot4(y1 & LOW FIFTH(2), x.s2, r)); \
        r = dot4((y2 >> 4) & LOW FIFTH(5), x.s5, dot4(y2 & LOW FIFTH(4), x.s4, r)); \
        r = dot4((y3 >> 4) & LOW FIFTH(7), x.s7, dot4(y3 & LOW FIFTH(6), x.s6, r)); \
        to[t * 128] += convert_float4(r) * (scale * (ed[b] * part)) + least * (es[b] * part); \
    }
#define NO_FIFTH(p)
#define A_FIFTH(p) | (((five >> (p)) & ONES) << 4)
DOWN_TILE(4) { DOWN_TILE_WHOLE(NO_FIFTH) }
#define DOWN_TILE_ZERO(NUMBERS, SCALES) \
    const float4 scale = A_SIXTEENTH(SCALES(tile, k)); \
    const int b0 = NUMBERS(tile, k) + quad; \
    const uint4 y0 = TEXEL(b0) ^ 0x88888888u, y1 = TEXEL(b0 + 8) ^ 0x88888888u, y2 = TEXEL(b0 + 16) ^ 0x88888888u, y3 = TEXEL(b0 + 24) ^ 0x88888888u; \
    EACH_USE { \
        THIS_USE \
        const uint8 x = vload8(b, eq); \
        int4 r = dot4(y0 & HIGH, x.s1, dot4((y0 << 4) & HIGH, x.s0, (int4)(0))); \
        r = dot4(y1 & HIGH, x.s3, dot4((y1 << 4) & HIGH, x.s2, r)); \
        r = dot4(y2 & HIGH, x.s5, dot4((y2 << 4) & HIGH, x.s4, r)); \
        r = dot4(y3 & HIGH, x.s7, dot4((y3 << 4) & HIGH, x.s6, r)); \
        to[t * 128] += convert_float4(r) * (scale * (ed[b] * part)); \
    }
DOWN_TILE(40) { DOWN_TILE_ZERO(NUMBERS40, SCALES40) }
DOWN_TILE(41) { DOWN_TILE_ZERO(NUMBERS41, SCALES41) }
DOWN_TILE(5) {
    const uint4 five = TEXEL(tile + 40 + quad);
    DOWN_TILE_WHOLE(A_FIFTH)
}

DOWN_TILE(6) {
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 h = TEXEL(tile + 32 + e * 8 + quad), y0 = TEXEL(tile + e * 16 + quad), y1 = TEXEL(tile + e * 16 + 8 + quad);
        const uint4 r0 = six(y0 & LOW, h), r1 = six((y0 >> 4) & LOW, h >> 2), r2 = six(y1 & LOW, h >> 4), r3 = six((y1 >> 4) & LOW, h >> 6);
        const float4 scale = halves(TEXEL(tile + 48 + e * 4 + quad / 2), quad);
        EACH_USE {
            THIS_USE
            const uint4 x = vload4(b * 2 + e, eq);
            to[t * 128] += ALL_FOUR(r0, r1, r2, r3) * (scale * (ed[b] * part));
        }
    }
}

DOWN_TILE(8) {
    const float4 one = halves(TEXEL(tile + 64 + quad / 2), quad);
    LOOP for (int e = 0; e < 2; ++e) {
        const uint4 r0 = TEXEL(tile + e * 32 + quad), r1 = TEXEL(tile + e * 32 + 8 + quad), r2 = TEXEL(tile + e * 32 + 16 + quad),
                    r3 = TEXEL(tile + e * 32 + 24 + quad);
        EACH_USE {
            THIS_USE
            const uint4 x = vload4(b * 2 + e, eq);
            to[t * 128] += ALL_FOUR(r0, r1, r2, r3) * (one * (ed[b] * part));
        }
    }
}

#define EXPERT_DOWN(KIND) \
    /* second half of all experts and of the shared one, added to the streams.  Workgroups: 64 blocks */ \
    WIDE_KERNEL expert_down_##KIND(weights w, int at, int at_shared, global const uint* eq, global const float* ed, global const float* es, global const int* work, \
                global const float* share, global const float* shared_weight, global const float* inject, global float* S, global const float* nw, \
                global uint* hq, global float* hd, global float* hs) { \
        const int lane = get_local_id(0), quad = lane % 8, j = get_group_id(0), count = work[0]; \
        local float4 shares[T * 128], o[T * 8]; \
        local float big[32], squares[32]; \
        { \
            const int k = lane / 8; \
            float d[T]; \
            float4 b[T]; \
            EACH_TOKEN { \
                d[t] = ed[(t * 9 + 8) * 16 + k] * shared_weight[t]; \
                b[t] = 0.0f; \
            } \
            DENSE_TILE(w, at_shared, j * 16 + k, quad, (global const uint4*) eq + (8 * 16 + k) * 2, 9 * 16 * 2, d, b); \
            EACH_TOKEN shares[t * 128 + lane] = b[t]; \
        } \
        LOOP for (int n = lane / 8; n < count * 16; n += 16) /* tiles of all experts, one after the other */ \
            down_tile_##KIND(w, at + ((work[1 + n / 16] * 64 + j) * 16 + n % 16) * TILE##KIND, n % 16, quad, work + WHO + n / 16 * MOST, eq, ed, es, share, \
                             shares + lane); \
        FENCE; \
        if (lane < 8) EACH_TOKEN o[t * 8 + lane] = gather_wide(shares + t * 128, quad); \
        FENCE; \
        EACH_TOKEN add_to_streams(lane, t, j, o + t * 8, inject, S, nw, hq, hd, hs, big, squares); \
    }

// ---- the output head: [T][N_VOCAB]. Workgroups: N_VOCAB / 32
KERNEL head(weights w, int at, global const uint* xq, global const float* xd, global float* logits) {
    const int lane = get_local_id(0), quad = lane % 8, strip = get_group_id(0);
    local float4 shares[T * 64];
    float4 acc[T];
    EACH_TOKEN acc[t] = 0.0f;
    LOOP for (int i = 0; i < 8; ++i) {
        const int k = lane / 8 + i * 8;
        float d[T];
        EACH_TOKEN d[t] = xd[t * 64 + k];
        HEAD_TILE(w, at, strip * 64 + k, quad, (global const uint4*) xq + k * 2, 128, d, acc);
    }
    EACH_TOKEN shares[t * 64 + lane] = acc[t];
    FENCE;
    if (lane < 8) EACH_TOKEN vstore4(gather(shares + t * 64, quad), 0, logits + t * N_VOCAB + strip * 32 + quad * 4);
}

// The most likely token of a tenth of the vocabulary; the CPU compares the ten. Of equal ones the first. Workgroups: T * 10
KERNEL winner(global const float* logits, global float* value, global int* id) {
    const int lane = get_local_id(0), g = get_group_id(0), from = g % 10 * (N_VOCAB / 10 / 256);
    global const float4* row = (global const float4*) (logits + g / 10 * N_VOCAB);
    float4 most = -MAXFLOAT;
    int4 line = 0;
    LOOP for (int i = 0; i < N_VOCAB / 10 / 256; ++i) {
        const float4 v = row[(from + i) * 64 + lane];
        const int4 more = v > most;
        most = select(most, v, more);
        line = select(line, (int4)(from + i), more);
    }
    const float m = sub_group_reduce_max(largest(most));
    const int4 ids = select((int4)(INT_MAX), (line * 64 + lane) * 4 + (int4)(0, 1, 2, 3), most == m);
    const int first = sub_group_reduce_min(min(min(ids.x, ids.y), min(ids.z, ids.w)));
    if (lane == 0) {
        value[g] = m;
        id[g] = first;
    }
}

// ---- the draft model (src/draft): 5 small layers whose rows are the known token and a mask for every guess. T: rows, or accepted tokens whose features
// are read. Its weights are Q4_K, a few of them Q6_K. Positions are kept in rings of 4,096, [layer][2 heads][position][128] in half precision.

#define DRAFT_RING 4096
#define DRAFT_WINDOW 2048
#define DRAFT_ROWS (DRAFT_WINDOW / PARTS)

// Q4_K for all rows, as tile8. s: step * sum of the block, for the rows' minimum
inline void tile4(weights w, int b, int quad, global const uint4* in, int apart, const float* d, const float* s, float4* acc) {
    int4 raw[T];
    {
        const uint4 y0 = TEXEL(b + quad), y1 = TEXEL(b + 8 + quad);
        const uint4 r0 = y0 & LOW, r1 = (y0 >> 4) & LOW, r2 = y1 & LOW, r3 = (y1 >> 4) & LOW;
        EACH_TOKEN {
            const uint4 x = in[t * apart];
            raw[t] = dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, (int4)(0)))));
        }
    }
    {
        const uint4 y0 = TEXEL(b + 16 + quad), y1 = TEXEL(b + 24 + quad);
        const uint4 r0 = y0 & LOW, r1 = (y0 >> 4) & LOW, r2 = y1 & LOW, r3 = (y1 >> 4) & LOW;
        EACH_TOKEN {
            const uint4 x = in[t * apart + 1];
            raw[t] = dot4(r3, x.w, dot4(r2, x.z, dot4(r1, x.y, dot4(r0, x.x, raw[t]))));
        }
    }
    const half8 z = as_half8(TEXEL(b + 32 + quad));
    const float4 scale = convert_float4(z.even), least = convert_float4(z.odd);
    EACH_TOKEN acc[t] += convert_float4(raw[t]) * (scale * d[t]) + least * s[t];
}

// a strip of 32 rows of Q4_K, or of Q6_K, times kb blocks of inputs. Afterwards lane 8 t + quad has 4 values of row t.
inline float4 product4(weights w, const int six_bits, int at, int strip, int kb, global const uint* xq, global const float* xd, global const float* xs, local float4* shares) {
    const int lane = get_local_id(0), quad = lane % 8;
    float4 acc[T];
    EACH_TOKEN acc[t] = 0.0f;
    LOOP for (int k = lane / 8; k < kb; k += 8) {
        float d[T], s[T];
        EACH_TOKEN {
            d[t] = xd[t * kb + k];
            s[t] = xs[t * kb + k];
        }
        if (six_bits)
            tile6(w, at + (strip * kb + k) * TILE6, quad, (global const uint4*) xq + k * 2, kb * 2, d, acc);
        else
            tile4(w, at + (strip * kb + k) * TILE4, quad, (global const uint4*) xq + k * 2, kb * 2, d, s, acc);
    }
    EACH_TOKEN shares[t * 64 + lane] = acc[t];
    FENCE;
    return lane < T * 8 ? gather(shares + lane / 8 * 64, quad) : (float4)(0.0f);
}

// a lane has a whole block of 32 values
inline void keep_block(const float8* v, int b, global uint* xq, global float* xd, global float* xs) {
    const float8 a = fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
    const float step = max(largest(a.lo), largest(a.hi)) / 127.0f;
    float s = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) {
        const uint x = to_word(v[i].lo, step), y = to_word(v[i].hi, step);
        vstore2((uint2)(x, y), b * 4 + i, xq);
        s += sum_of(x) + sum_of(y);
    }
    xd[b] = step;
    xs[b] = s * step;
}

// the main model's features of accepted tokens in 8 bits. mixed: [5][MOST][N_EMBD]; blocks: [T][320]. Workgroups: T x 5
KERNEL draft_features(global const float* mixed, global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), k = get_group_id(0) % 5, t = get_group_id(0) / 5;
    float8 v[4];
    UNROLL for (int i = 0; i < 4; ++i) v[i] = vload8(i, mixed + (k * MOST + t) * N_EMBD + lane * 32);
    keep_block(v, t * 320 + k * 64 + lane, xq, xd, xs);
}

// any product: kb blocks of inputs, 32 rows of output per workgroup, rows of `wide` values
#define DRAFT_PRODUCT(name, six_bits) \
    KERNEL name(weights w, int at, int kb, int wide, global const uint* xq, global const float* xd, global const float* xs, global float* out) { \
        const int lane = get_local_id(0), strip = get_group_id(0); \
        local float4 shares[T * 64]; \
        const float4 o = product4(w, six_bits, at, strip, kb, xq, xd, xs, shares); \
        if (lane < T * 8) vstore4(o, 0, out + lane / 8 * wide + strip * 32 + lane % 8 * 4); \
    }
DRAFT_PRODUCT(draft_product, 0)
DRAFT_PRODUCT(draft_product6, 1)

// Keys and values of all layers for accepted tokens. table: [layers][k, v][texel, 6 bits or not]; out: [T][layers][k: 256, v: 256].
// Workgroups: layers x 2 x 8 strips
KERNEL draft_kept(weights w, global const int* table, int layers, global const uint* xq, global const float* xd, global const float* xs, global float* out) {
    const int lane = get_local_id(0), g = get_group_id(0), which = g / 8, strip = g % 8, at = table[which * 2];
    local float4 shares[T * 64];
    const float4 o = table[which * 2 + 1] ? product4(w, 1, at, strip, 64, xq, xd, xs, shares) : product4(w, 0, at, strip, 64, xq, xd, xs, shares);
    if (lane < T * 8) vstore4(o, 0, out + lane / 8 * layers * 512 + which * 256 + strip * 32 + lane % 8 * 4);
}

// queries [T][N_EMBD], and keys and values [T][k: 256, v: 256] of a layer. six_bits: 1 for the queries' weights, 2 for the keys', 4 for the values'.
// Workgroups: 64 + 8 + 8 strips
KERNEL draft_qkv(weights w, int at_q, int at_k, int at_v, int six_bits, global const uint* xq, global const float* xd, global const float* xs,
                 global float* q, global float* kv) {
    const int lane = get_local_id(0), g = get_group_id(0), which = g < 64 ? 0 : g / 8 - 7, strip = which ? g % 8 : g, at = which == 0 ? at_q : which == 1 ? at_k : at_v;
    local float4 shares[T * 64];
    const float4 o = six_bits >> which & 1 ? product4(w, 1, at, strip, 64, xq, xd, xs, shares) : product4(w, 0, at, strip, 64, xq, xd, xs, shares);
    if (lane < T * 8) vstore4(o, 0, (which ? kv + lane / 8 * 512 + (which - 1) * 256 : q + lane / 8 * N_EMBD) + strip * 32 + lane % 8 * 4);
}

// x times its norm and weights, in 8 bits. Workgroups: T
KERNEL draft_norm(global const float* x, global const float* nw, global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), t = get_group_id(0);
    float8 v[4];
    float s = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) {
        v[i] = vload8(i, x + t * N_EMBD + lane * 32);
        s += dot(v[i].lo, v[i].lo) + dot(v[i].hi, v[i].hi);
    }
    const float f = 1.0f / sqrt(sub_group_reduce_add(s) / N_EMBD + EPS);
    UNROLL for (int i = 0; i < 4; ++i) v[i] *= vload8(i, nw + lane * 32) * f;
    keep_block(v, t * 64 + lane, xq, xd, xs);
}

// Every channel's mix of this row and the row before. gates: [T][512], 128 groups of channels each for (before: this row, the row before), (behind: the
// same); base: [2][2][N_EMBD]
inline void mix_rows(global const float* x, global const float* gates, global const float* base, int behind, int t, float8* v) {
    const int lane = get_local_id(0);
    UNROLL for (int i = 0; i < 4; ++i) {
        const int at = lane * 32 + i * 8, group = lane * 2 + i / 2;
        global const float* g = gates + t * 512 + behind * 256 + group;
        global const float* b = base + behind * 2 * N_EMBD + at;
        v[i] = (g[0] + vload8(0, b)) * vload8(0, x + t * N_EMBD + at);
        if (t) v[i] += (g[128] + vload8(0, b + N_EMBD)) * vload8(0, x + (t - 1) * N_EMBD + at);
    }
}

// Before a layer's part. h: [T][N_EMBD]; the input is h times its norm and weights. Workgroups: T
KERNEL draft_before(global const float* h, global const float* nw, global const float* norms, global const float* gates, global const float* base,
                    global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), t = get_group_id(0);
    float8 v[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        const int at = lane * 32 + i * 8, group = lane * 2 + i / 2;
        global const float *g = gates + t * 512 + group, *b = base + at;
        v[i] = (g[0] + vload8(0, b)) * vload8(0, h + t * N_EMBD + at) * norms[t];
        if (t) v[i] += (g[128] + vload8(0, b + N_EMBD)) * vload8(0, h + (t - 1) * N_EMBD + at) * norms[t - 1];
        v[i] *= vload8(0, nw + at);
    }
    keep_block(v, t * 64 + lane, xq, xd, xs);
}

// Behind it: the part's output y goes through the mix and is added to h. Then h times the next norm and weights in 8 bits; the norms' factors stay in
// norms [T]. Workgroups: T
KERNEL draft_behind(global const float* y, global const float* gates, global const float* base, global const float* nw, global float* h,
                    global float* norms, global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), t = get_group_id(0);
    float8 v[4];
    mix_rows(y, gates, base, 1, t, v);
    float s = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) {
        v[i] += vload8(i, h + t * N_EMBD + lane * 32);
        vstore8(v[i], i, h + t * N_EMBD + lane * 32);
        s += dot(v[i].lo, v[i].lo) + dot(v[i].hi, v[i].hi);
    }
    const float f = 1.0f / sqrt(sub_group_reduce_add(s) / N_EMBD + EPS);
    UNROLL for (int i = 0; i < 4; ++i) v[i] *= vload8(i, nw + lane * 32) * f;
    keep_block(v, t * 64 + lane, xq, xd, xs);
    if (lane == 0) norms[t] = f;
}

// the start: row 0 is the known token, the others are masks. rows: their two embeddings. As the end of draft_behind. Workgroups: T
KERNEL draft_begin(global const float* rows, global const float* nw, global float* h, global float* norms, global uint* xq, global float* xd,
                   global float* xs) {
    const int lane = get_local_id(0), t = get_group_id(0);
    float8 v[4];
    float s = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) {
        v[i] = vload8(i, rows + (t ? N_EMBD : 0) + lane * 32);
        vstore8(v[i], i, h + t * N_EMBD + lane * 32);
        s += dot(v[i].lo, v[i].lo) + dot(v[i].hi, v[i].hi);
    }
    const float f = 1.0f / sqrt(sub_group_reduce_add(s) / N_EMBD + EPS);
    UNROLL for (int i = 0; i < 4; ++i) v[i] *= vload8(i, nw + lane * 32) * f;
    keep_block(v, t * 64 + lane, xq, xd, xs);
    if (lane == 0) norms[t] = f;
}

// 128 values, 2 per lane: all of them turn, in pairs (i, i + 64)
inline float2 turn_all(int lane, float2 x, global const float* angles, local float* pairs) {
    vstore2(x, lane, pairs);
    FENCE;
    if (lane < 32) x = x * vload2(lane, angles) - vload2(lane + 32, pairs) * vload2(lane + 32, angles);
    else x = vload2(lane - 32, pairs) * vload2(lane, angles) + x * vload2(lane - 32, angles);
    FENCE;
    return x;
}

// Keys and values of T accepted tokens go into the rings. kv: [T][layers][k: 2 x 128, v: 2 x 128]; norms: [layers][128]. where[0]: the position of
// row 0. Workgroups: layers x 2 heads
KERNEL draft_keep(global const float* kv, int layers, global const float* norms, global const int* where, global const float* angles, global half* K,
                  global half* V) {
    const int lane = get_local_id(0), g = get_group_id(0), l = g / 2, a = g % 2;
    local float pairs[128];
    EACH_TOKEN {
        global const float* from = kv + (t * layers + l) * 512 + a * 128;
        float2 x = vload2(lane, from);
        x *= 1.0f / sqrt(sub_group_reduce_add(dot(x, x)) / 128.0f + EPS) * vload2(lane, norms + l * 128);
        x = turn_all(lane, x, angles + t * 128, pairs);
        const size_t at = (size_t) (g * DRAFT_RING + ((where[0] + t) & (DRAFT_RING - 1))) * 64 + lane;
        vstore_half2(x, at, K);
        vstore_half2(vload2(lane, from + 256), at, V);
    }
}

// Of the draft's rows: queries get their norm and position, and keys and values go into the layer's rings. kv: [T][k: 2 x 128, v: 2 x 128]. where[1]: the
// position of row 0. Workgroups: 16 + 2 heads
KERNEL draft_turned(global const float* in, global const float* query_norm, global const float* angles, global float* q, global const float* kv,
                    global const float* key_norm, global const int* where, global half* K, global half* V) {
    const int lane = get_local_id(0), h = get_group_id(0), a = h - 16;
    local float pairs[128];
    EACH_TOKEN {
        global const float* from = h < 16 ? in + t * N_EMBD + h * 128 : kv + t * 512 + a * 128;
        float2 x = vload2(lane, from);
        x *= 1.0f / sqrt(sub_group_reduce_add(dot(x, x)) / 128.0f + EPS) * vload2(lane, h < 16 ? query_norm : key_norm);
        x = turn_all(lane, x, angles + t * 128, pairs);
        if (h < 16) {
            vstore2(x, lane, q + t * N_EMBD + h * 128);
        } else {
            const size_t at = (size_t) (a * DRAFT_RING + ((where[1] + t) & (DRAFT_RING - 1))) * 64 + lane;
            vstore_half2(x, at, K);
            vstore_half2(vload2(lane, from + 256), at, V);
        }
    }
}

// Attention to the last DRAFT_WINDOW positions, in two steps as in the main model. fit: [T][2][PARTS][DRAFT_ROWS][8], top [T][2][PARTS][8].
// where[1]: the position of row 0. Workgroups: T x 2 x PARTS
KERNEL draft_attend(global const float* q, global const half* K, global const int* where, global float* fit, global float* top) {
    const int lane = get_local_id(0), g = get_group_id(0), part = g % PARTS, a = g / PARTS % 2, t = g / PARTS / 2;
    const int end = where[1] + t + 1, begin = max(0, end - DRAFT_WINDOW), m = end - begin;
    local float8 query[8 * 16], m8[64];
    if (lane < 16) UNROLL for (int h = 0; h < 8; ++h) query[lane * 8 + h] = vload8(lane, q + t * N_EMBD + (a * 8 + h) * 128);
    FENCE;
    float8 best = -MAXFLOAT;
    for (int i = lane; i * PARTS + part < m; i += 64) {
        global const half* k = K + (size_t) (a * DRAFT_RING + ((begin + i * PARTS + part) & (DRAFT_RING - 1))) * 128;
        float s[8];
        UNROLL for (int h = 0; h < 8; ++h) s[h] = 0.0f;
        LOOP for (int b = 0; b < 16; b += 2) {
            const float8 x = vload_half8(b, k), y = vload_half8(b + 1, k);
            UNROLL for (int h = 0; h < 8; ++h) {
                const float8 u = query[b * 8 + h], v = query[b * 8 + 8 + h];
                s[h] += dot(x.lo, u.lo) + dot(x.hi, u.hi) + dot(y.lo, v.lo) + dot(y.hi, v.hi);
            }
        }
        const float8 r = (float8)(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]) * 0.08838834764f; // 1 / sqrt(128)
        vstore8(r, g * DRAFT_ROWS + i, fit);
        best = fmax(best, r);
    }
    best = most8(best, m8);
    if (lane == 0) vstore8(best, g, top);
}

// sums [T][2][PARTS][8][128], shares [T][2][PARTS][8]. A lane takes 2 of the 128 values. Workgroups: T x 2 x PARTS
KERNEL draft_collect(global const float* fit, global const float* top, global const half* V, global const int* where, global float* sums,
                     global float* shares) {
    const int lane = get_local_id(0), g = get_group_id(0), part = g % PARTS, a = g / PARTS % 2, t = g / PARTS / 2;
    const int end = where[1] + t + 1, begin = max(0, end - DRAFT_WINDOW), m = end - begin;
    local float8 weight[DRAFT_ROWS], m8[64];
    float8 best = vload8(g - part, top);
    UNROLL for (int i = 1; i < PARTS; ++i) best = fmax(best, vload8(g - part + i, top));
    float8 all = 0.0f;
    for (int i = lane; i * PARTS + part < m; i += 64) {
        weight[i] = exp(vload8(g * DRAFT_ROWS + i, fit) - best);
        all += weight[i];
    }
    all = total8(all, m8);
    if (lane == 0) vstore8(all, g, shares);
    FENCE;
    float8 x = 0.0f, y = 0.0f; // one value of all 8 heads
    for (int i = 0; i * PARTS + part < m; ++i) {
        const float2 v = vload_half2((size_t) (a * DRAFT_RING + ((begin + i * PARTS + part) & (DRAFT_RING - 1))) * 64 + lane, V);
        x += weight[i] * v.x;
        y += weight[i] * v.y;
    }
    sums += g * 8 * 128 + lane * 2;
#define TWO(h) vstore2((float2)(x.s##h, y.s##h), 0, sums + h * 128);
    TWO(0) TWO(1) TWO(2) TWO(3) TWO(4) TWO(5) TWO(6) TWO(7)
#undef TWO
}

// the parts together, in 8 bits: [T][64 blocks]. A lane has a block. Workgroups: T
KERNEL draft_attended(global const float* sums, global const float* shares, global uint* xq, global float* xd, global float* xs) {
    const int lane = get_local_id(0), t = get_group_id(0), h = lane / 4, first = (t * 2 + h / 8) * PARTS;
    float8 v[4];
    float all = 0.0f;
    UNROLL for (int i = 0; i < 4; ++i) v[i] = 0.0f;
    UNROLL for (int p = 0; p < PARTS; ++p) {
        all += shares[(first + p) * 8 + h % 8];
        UNROLL for (int i = 0; i < 4; ++i) v[i] += vload8(i, sums + ((first + p) * 8 + h % 8) * 128 + lane % 4 * 32);
    }
    UNROLL for (int i = 0; i < 4; ++i) v[i] /= all;
    keep_block(v, t * 64 + lane, xq, xd, xs);
}

// the feed-forward part's inner values, [T][192 blocks]. Workgroups: 192 strips
KERNEL draft_inner(weights w, int at_gate, int at_up, global const uint* xq, global const float* xd, global const float* xs, global uint* eq,
                   global float* ed, global float* es) {
    const int lane = get_local_id(0), strip = get_group_id(0);
    local float4 shares[T * 64];
    local float big[128];
    const float4 a = product4(w, 0, at_gate, strip, 64, xq, xd, xs, shares);
    FENCE;
    const float4 b = product4(w, 0, at_up, strip, 64, xq, xd, xs, shares);
    FENCE;
    keep_inner(lane, lane < T * 8, a, b, lane / 8 * 192 + strip, eq, ed, es, big);
}

// scores of the short list, [T][16384 x 2] of the output head's first rows. Workgroups: strips
KERNEL draft_scores(weights w, int at, global const uint* xq, global const float* xd, int wide, global float* out) {
    const int lane = get_local_id(0), quad = lane % 8, strip = get_group_id(0);
    local float4 shares[T * 64];
    float4 acc[T];
    EACH_TOKEN acc[t] = 0.0f;
    LOOP for (int i = 0; i < 8; ++i) {
        const int k = lane / 8 + i * 8;
        float d[T];
        EACH_TOKEN d[t] = xd[t * 64 + k];
        HEAD_TILE(w, at, strip * 64 + k, quad, (global const uint4*) xq + k * 2, 128, d, acc);
    }
    EACH_TOKEN shares[t * 64 + lane] = acc[t];
    FENCE;
    if (lane < T * 8) vstore4(gather(shares + lane / 8 * 64, quad), 0, out + lane / 8 * wide + strip * 32 + quad * 4);
}

// scores of single words that are not on the short list, one per workgroup. A lane has one block of the inputs.
KERNEL draft_extra(weights w, int at, global const int* ids, global const uint* xq, global const float* xd, int wide, global float* out) {
    const int k = get_local_id(0), g = get_group_id(0), id = ids[g], quad = id % 32 / 4, which = id % 4;
    float d[T];
    float4 acc[T];
    EACH_TOKEN {
        d[t] = xd[t * 64 + k];
        acc[t] = 0.0f;
    }
    HEAD_TILE(w, at, id / 32 * 64 + k, quad, (global const uint4*) xq + k * 2, 128, d, acc);
    EACH_TOKEN {
        const float s = which == 0 ? acc[t].x : which == 1 ? acc[t].y : which == 2 ? acc[t].z : acc[t].w;
        const float all = sub_group_reduce_add(s);
        if (k == 0) out[t * wide + g] = all;
    }
}
