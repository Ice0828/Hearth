// Q5_0 x f32 GEMM for Adreno OpenCL, adapted from llama.cpp
// ggml/src/ggml-opencl/kernels/mul_mm_q5_0_f32_l4_lm.cl (Apache-2.0 / MIT),
// reworked to read native ggml block_q5_0 layout (22 B/32 elems).
//
// Tile: BM weight rows (output m), BN tokens (n), BK=32 (one Q5_0 block).
// WG=(BM/TM)*(BN/TN). Each work-item computes TM x TN outputs, f32 accum.
// Local tiles can be half or float; VEC_LOAD uses half4/float4 local loads.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef KERNEL_NAME
#define KERNEL_NAME gemm_q5_0
#endif
#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 64
#endif
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 8
#endif
#ifndef HALF_LOCAL
#define HALF_LOCAL 0
#endif
#ifndef ACC_HALF
#define ACC_HALF 0
#endif
#ifndef VEC_LOAD
#define VEC_LOAD 0
#endif

#define BK 32
#define WG ((BM / TM) * (BN / TN))
#define LOAD_VEC_A 8
#define LOAD_VEC_B 4

#if HALF_LOCAL
typedef half local_t;
#else
typedef float local_t;
#endif

__kernel void KERNEL_NAME(
    __global const uchar * weights, // [m][k/32] packed Q5_0 blocks (22 B)
    __global const float * act,     // [n][k]
    __global float * dst,           // [n][m]
    const int m,
    const int n,
    const int k,
    const int nblocks)
{
    __local local_t buf_a[BK * BM];
    __local local_t buf_b[BK * BN];

    const int ir = get_group_id(0); // weight row tile
    const int ic = get_group_id(1); // token tile
    const int tid = get_local_id(0);

    const int th_r = tid % (BM / TM);
    const int th_c = tid / (BM / TM);

    const int loadr_a = tid % 4;            // qs chunk (0..3)
    const int loadc_a = tid / 4;            // row within tile
    const int loadstride_a = WG * LOAD_VEC_A / BK; // rows per iteration

    const int loadr_b = tid % (BK / LOAD_VEC_B);   // 0..7
    const int loadc_b = tid / (BK / LOAD_VEC_B);   // token within tile
    const int loadstride_b = WG * LOAD_VEC_B / BK; // tokens per iteration

#if HALF_LOCAL && TM == 4 && VEC_LOAD && (TN % 4 == 0)
    float4 sumv[TN];
    #pragma unroll
    for (int i = 0; i < TN; ++i) sumv[i] = (float4)(0.0f);
#else
    float sums[TM * TN];
#if ACC_HALF
    half sums_h[TM * TN];
    #pragma unroll
    for (int i = 0; i < TM * TN; ++i) { sums[i] = 0.0f; sums_h[i] = (half)0.0f; }
#else
    #pragma unroll
    for (int i = 0; i < TM * TN; ++i) sums[i] = 0.0f;
#endif
#endif

    for (int kb = 0; kb < nblocks; ++kb) {
        // ---- load/dequantize A tile: rows [ir*BM, +BM), block kb ----
        for (int l = 0; l < BM; l += loadstride_a) {
            const int row_in_tile = loadc_a + l;
            if (row_in_tile >= BM) continue;
            const int row = ir * BM + row_in_tile;
            const int kbase = loadr_a * 4;
            if (row < m) {
                const __global uchar * p = weights + ((size_t)row * nblocks + kb) * 22;
                const float d = (float)as_half((ushort)(p[0] | (p[1] << 8)));
                const uint qh = (uint)p[2] | ((uint)p[3] << 8) | ((uint)p[4] << 16) | ((uint)p[5] << 24);
                const uchar4 q = vload4(0, p + 6 + loadr_a * 4);
                const uint qh_lo = qh >> (loadr_a * 4);
                const uint qh_hi = qh >> (loadr_a * 4 + 16);
                const uchar4 b_lo = (uchar4)(qh_lo & 1u, (qh_lo >> 1) & 1u, (qh_lo >> 2) & 1u, (qh_lo >> 3) & 1u);
                const uchar4 b_hi = (uchar4)(qh_hi & 1u, (qh_hi >> 1) & 1u, (qh_hi >> 2) & 1u, (qh_hi >> 3) & 1u);
                const float4 v1 = (convert_float4((q & (uchar4)(0x0f)) | (b_lo << (uchar)4)) - 16.0f) * d;
                const float4 v2 = (convert_float4((q >> (uchar)4) | (b_hi << (uchar)4)) - 16.0f) * d;
#if HALF_LOCAL
                buf_a[(kbase +  0) * BM + row_in_tile] = convert_half(v1.s0);
                buf_a[(kbase +  1) * BM + row_in_tile] = convert_half(v1.s1);
                buf_a[(kbase +  2) * BM + row_in_tile] = convert_half(v1.s2);
                buf_a[(kbase +  3) * BM + row_in_tile] = convert_half(v1.s3);
                buf_a[(kbase + 16) * BM + row_in_tile] = convert_half(v2.s0);
                buf_a[(kbase + 17) * BM + row_in_tile] = convert_half(v2.s1);
                buf_a[(kbase + 18) * BM + row_in_tile] = convert_half(v2.s2);
                buf_a[(kbase + 19) * BM + row_in_tile] = convert_half(v2.s3);
#else
                buf_a[(kbase +  0) * BM + row_in_tile] = v1.s0;
                buf_a[(kbase +  1) * BM + row_in_tile] = v1.s1;
                buf_a[(kbase +  2) * BM + row_in_tile] = v1.s2;
                buf_a[(kbase +  3) * BM + row_in_tile] = v1.s3;
                buf_a[(kbase + 16) * BM + row_in_tile] = v2.s0;
                buf_a[(kbase + 17) * BM + row_in_tile] = v2.s1;
                buf_a[(kbase + 18) * BM + row_in_tile] = v2.s2;
                buf_a[(kbase + 19) * BM + row_in_tile] = v2.s3;
#endif
            } else {
                buf_a[(kbase +  0) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase +  1) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase +  2) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase +  3) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase + 16) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase + 17) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase + 18) * BM + row_in_tile] = (local_t)0;
                buf_a[(kbase + 19) * BM + row_in_tile] = (local_t)0;
            }
        }

        // ---- load B activation tile: tokens [ic*BN, +BN), k block kb ----
        for (int l = 0; l < BN; l += loadstride_b) {
            const int tok_in_tile = loadc_b + l;
            if (tok_in_tile >= BN) continue;
            const int tok = ic * BN + tok_in_tile;
            const int kb_off = kb * BK + loadr_b * 4;
            if (tok < n) {
                const __global float4 * rowp = (const __global float4 *)(act + (size_t)tok * k + kb_off);
                const float4 v = *rowp;
#if HALF_LOCAL
                buf_b[(loadr_b * 4 + 0) * BN + tok_in_tile] = convert_half(v.s0);
                buf_b[(loadr_b * 4 + 1) * BN + tok_in_tile] = convert_half(v.s1);
                buf_b[(loadr_b * 4 + 2) * BN + tok_in_tile] = convert_half(v.s2);
                buf_b[(loadr_b * 4 + 3) * BN + tok_in_tile] = convert_half(v.s3);
#else
                buf_b[(loadr_b * 4 + 0) * BN + tok_in_tile] = v.s0;
                buf_b[(loadr_b * 4 + 1) * BN + tok_in_tile] = v.s1;
                buf_b[(loadr_b * 4 + 2) * BN + tok_in_tile] = v.s2;
                buf_b[(loadr_b * 4 + 3) * BN + tok_in_tile] = v.s3;
#endif
            } else {
                buf_b[(loadr_b * 4 + 0) * BN + tok_in_tile] = (local_t)0;
                buf_b[(loadr_b * 4 + 1) * BN + tok_in_tile] = (local_t)0;
                buf_b[(loadr_b * 4 + 2) * BN + tok_in_tile] = (local_t)0;
                buf_b[(loadr_b * 4 + 3) * BN + tok_in_tile] = (local_t)0;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

#if HALF_LOCAL && TM == 4 && VEC_LOAD && (TN % 4 == 0)
        for (int i = 0; i < BK; ++i) {
            const half4 a_h = *((__local const half4 *)(buf_a + i * BM + th_r * 4));
            const float4 ca = convert_float4(a_h);
            #pragma unroll
            for (int cc4 = 0; cc4 < TN; cc4 += 4) {
                const half4 b_h = *((__local const half4 *)(buf_b + i * BN + th_c * TN + cc4));
                const float4 cbv = convert_float4(b_h);
                sumv[cc4 + 0] = mad(ca, (float4)(cbv.s0), sumv[cc4 + 0]);
                sumv[cc4 + 1] = mad(ca, (float4)(cbv.s1), sumv[cc4 + 1]);
                sumv[cc4 + 2] = mad(ca, (float4)(cbv.s2), sumv[cc4 + 2]);
                sumv[cc4 + 3] = mad(ca, (float4)(cbv.s3), sumv[cc4 + 3]);
            }
        }
#else
        for (int i = 0; i < BK; ++i) {
            float cache_a[TM];
            float cache_b[TN];
            #pragma unroll
            for (int j = 0; j < TM; ++j) cache_a[j] = (float)buf_a[i * BM + th_r * TM + j];
            #pragma unroll
            for (int j = 0; j < TN; ++j) cache_b[j] = (float)buf_b[i * BN + th_c * TN + j];
#if ACC_HALF
            #pragma unroll
            for (int cc = 0; cc < TN; ++cc) {
                #pragma unroll
                for (int cr = 0; cr < TM; ++cr) {
                    const int idx = cc * TM + cr;
                    sums_h[idx] = mad((half)cache_a[cr], (half)cache_b[cc], sums_h[idx]);
                }
            }
#else
            #pragma unroll
            for (int cc = 0; cc < TN; ++cc) {
                #pragma unroll
                for (int cr = 0; cr < TM; ++cr) {
                    const int idx = cc * TM + cr;
                    sums[idx] = mad(cache_a[cr], cache_b[cc], sums[idx]);
                }
            }
#endif
        }
#endif
#if ACC_HALF && !(HALF_LOCAL && TM == 4 && VEC_LOAD && (TN % 4 == 0))
        if ((kb & 3) == 3) {
            #pragma unroll
            for (int i = 0; i < TM * TN; ++i) { sums[i] += (float)sums_h[i]; sums_h[i] = (half)0.0f; }
        }
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int dr = ir * BM + th_r * TM;
    const int dc = ic * BN + th_c * TN;
#if HALF_LOCAL && TM == 4 && VEC_LOAD && (TN % 4 == 0)
    #pragma unroll
    for (int cc = 0; cc < TN; ++cc) {
        if (dc + cc < n) {
            float4 v = sumv[cc];
            const float vals[4] = { v.s0, v.s1, v.s2, v.s3 };
            for (int cr = 0; cr < 4; ++cr) {
                if (dr + cr < m) {
                    dst[(size_t)(dc + cc) * m + dr + cr] = vals[cr];
                }
            }
        }
    }
#else
#if ACC_HALF
    #pragma unroll
    for (int i = 0; i < TM * TN; ++i) sums[i] += (float)sums_h[i];
#endif
    #pragma unroll
    for (int cc = 0; cc < TN; ++cc) {
        #pragma unroll
        for (int cr = 0; cr < TM; ++cr) {
            if (dr + cr < m && dc + cc < n) {
                dst[(size_t)(dc + cc) * m + dr + cr] = sums[cc * TM + cr];
            }
        }
    }
#endif
}
