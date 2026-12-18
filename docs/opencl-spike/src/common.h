// Deterministic test-data generation + Q5_0 block layout + fp16 conversions.
// Shared verbatim by the device benchmark (cl_bench.cpp) and the host CPU
// reference validator (host_validate.cpp), so both sides see identical bytes.
#pragma once

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vector>

// ggml block_q5_0: QK5_0=32, d(fp16,2B) + qh(4B) + qs(16B) = 22 bytes.
// Note: task text said "qh 8B" but ggml-common.h has qh[QK5_0/8] = 4 bytes
// (22 B total); we use the real ggml layout.
struct Q5_0Block {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
} __attribute__((packed));
static_assert(sizeof(Q5_0Block) == 22, "Q5_0Block must be 22 bytes");

static inline uint16_t fp32_to_fp16(float value) {
    uint32_t x = 0;
    memcpy(&x, &value, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x7f800000u) {
        if (absx > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    if (absx == 0) return (uint16_t)sign;
    const int32_t e = (int32_t)((x >> 23) & 0xff) - 127;
    const uint32_t m = x & 0x7fffffu;
    if (e >= -14) {
        if (e > 15) return (uint16_t)(sign | 0x7c00u);
        uint32_t half_exp = (uint32_t)(e + 15);
        uint32_t sig = m | 0x800000u;
        uint32_t res = sig >> 13;
        uint32_t rem = sig & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
        if (res == 0x800u) {
            res = 0;
            half_exp++;
            if (half_exp >= 31u) return (uint16_t)(sign | 0x7c00u);
        }
        return (uint16_t)(sign | (half_exp << 10) | (res & 0x3ffu));
    }
    // subnormal / underflow
    if (e < -25) return (uint16_t)sign;
    const uint32_t sig = m | 0x800000u;
    const int shift = 13 + (-14 - e);
    if (shift >= 32) return (uint16_t)sign;
    uint32_t res = sig >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t rem = sig & mask;
    const uint32_t half_ulp = 1u << (shift - 1);
    if (rem > half_ulp || (rem == half_ulp && (res & 1u))) res++;
    if (res >= 0x400u) return (uint16_t)(sign | 0x0400u);
    return (uint16_t)(sign | res);
}

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3ffu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline uint32_t load_u32_le(const uint8_t * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void store_u32_le(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff);
    p[3] = (uint8_t)((v >> 24) & 0xff);
}

// Matches ggml quantize_row_q5_0_ref.
static inline void quantize_q5_0_block(const float * x, Q5_0Block * y) {
    float amax = 0.0f;
    float maxv = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) { amax = fabsf(v); maxv = v; }
    }
    const float d = maxv / -16.0f;
    const float id = d ? 1.0f / d : 0.0f;
    y->d = fp32_to_fp16(d);
    uint32_t qh = 0;
    for (int j = 0; j < 16; ++j) {
        const float x0 = x[j] * id;
        const float x1 = x[16 + j] * id;
        int xi0 = (int)(x0 + 16.5f);
        int xi1 = (int)(x1 + 16.5f);
        if (xi0 > 31) xi0 = 31;
        if (xi1 > 31) xi1 = 31;
        if (xi0 < 0) xi0 = 0;
        if (xi1 < 0) xi1 = 0;
        y->qs[j] = (uint8_t)((xi0 & 0x0f) | ((xi1 & 0x0f) << 4));
        qh |= ((uint32_t)(xi0 & 0x10) >> 4) << (j + 0);
        qh |= ((uint32_t)(xi1 & 0x10) >> 4) << (j + 16);
    }
    store_u32_le(y->qh, qh);
}

// Matches ggml dequantize_row_q5_0 for one block.
static inline void dequantize_q5_0_block(const Q5_0Block * b, float * out) {
    const float d = fp16_to_fp32(b->d);
    const uint32_t qh = load_u32_le(b->qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10);
        const int32_t x0 = (((int32_t)b->qs[j] & 0x0f) | xh0) - 16;
        const int32_t x1 = (((int32_t)b->qs[j] >> 4) | xh1) - 16;
        out[j] = (float)x0 * d;
        out[j + 16] = (float)x1 * d;
    }
}

// Deterministic PRNG (xorshift64*), identical on host and device.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    inline uint32_t next_u32() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return (uint32_t)((x * 2685821657736338717ull) >> 32);
    }
    inline float next_f32(float scale = 0.5f) {
        const uint32_t u = next_u32() & 0xffffffu;
        return ((float)u / 16777216.0f * 2.0f - 1.0f) * scale;
    }
};

// GEMM inputs: A weights [m rows][k cols] in Q5_0 blocks (row-major, k/32 blocks
// per row), B activations [n tokens][k cols] row-major f32.
static inline void gen_gemm_inputs(int m, int n, int k,
                                   std::vector<Q5_0Block> & A,
                                   std::vector<float> & B) {
    const int nblocks = k / 32;
    A.resize((size_t)m * nblocks);
    Rng rw(0x1234abcd5678ef90ull);
    float tmp[32];
    for (int r = 0; r < m; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            for (int j = 0; j < 32; ++j) tmp[j] = rw.next_f32(0.5f);
            quantize_q5_0_block(tmp, &A[(size_t)r * nblocks + b]);
        }
    }
    B.resize((size_t)n * k);
    Rng rb(0x0fedcba987654321ull);
    for (size_t i = 0; i < B.size(); ++i) B[i] = rb.next_f32(0.5f);
}

// FA inputs: Q/K/V as fp16 [n_head][seq][64].
static inline void gen_fa_inputs(int n_head, int n_q, int n_kv, int D,
                                 std::vector<uint16_t> & Q,
                                 std::vector<uint16_t> & K,
                                 std::vector<uint16_t> & V) {
    Q.resize((size_t)n_head * n_q * D);
    K.resize((size_t)n_head * n_kv * D);
    V.resize((size_t)n_head * n_kv * D);
    Rng rq(0x1111222233334444ull);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = fp32_to_fp16(rq.next_f32(0.5f));
    Rng rk(0x5555666677778888ull);
    for (size_t i = 0; i < K.size(); ++i) K[i] = fp32_to_fp16(rk.next_f32(0.5f));
    Rng rv(0x9999aaaabbbbccccull);
    for (size_t i = 0; i < V.size(); ++i) V[i] = fp32_to_fp16(rv.next_f32(0.5f));
}
