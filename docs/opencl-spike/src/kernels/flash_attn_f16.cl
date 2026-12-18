// Tiled FlashAttention f16 for Whisper shapes (D=64, non-causal, no mask).
// Adapted from llama.cpp ggml/src/ggml-opencl/kernels/flash_attn_f16.cl
// (Apache-2.0 / MIT): one work-item per query row, WG=BLOCK_M=64 (one Adreno
// wave), K/V tiles staged in local memory, 2-pass online softmax with f32
// accumulation, half inputs. Simplified for the microbenchmark: single KV
// head (GQA ratio 1), no mask/alibi/softcap/sinks, BLOCK_N configurable.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef BLOCK_N
#define BLOCK_N 32
#endif
#ifndef KERNEL_NAME
#define KERNEL_NAME flash_attn_f16
#endif
#define BLOCK_M 64
#define WG_SIZE 64
#define DK 64
#define DV 64
#define DK_VEC 16
#define DV_VEC 16
#define FA_M_INIT (-3.0e38f)

__kernel void KERNEL_NAME(
    __global const half * Q, // [n_head][n_q][64]
    __global const half * K, // [n_head][n_kv][64]
    __global const half * V, // [n_head][n_kv][64]
    __global float * O,      // [n_head][n_q][64]
    const float scale,
    const int n_q,
    const int n_kv,
    const int n_head)
{
    const int tid = get_local_id(0);
    const int block_q_idx = get_group_id(0);
    const int head_idx = get_group_id(1);
    const int my_query_row = block_q_idx * BLOCK_M + tid;

    const __global half4 * q_base = (const __global half4 *)(Q + (size_t)head_idx * n_q * DK);
    const __global half4 * k_base = (const __global half4 *)(K + (size_t)head_idx * n_kv * DK);
    const __global half4 * v_base = (const __global half4 *)(V + (size_t)head_idx * n_kv * DK);
    __global float4 * o_base = (__global float4 *)(O + (size_t)head_idx * n_q * DV);

    float4 q_priv[DK_VEC];
    if (my_query_row < n_q) {
        const __global half4 * q_ptr = q_base + (size_t)my_query_row * DK_VEC;
        #pragma unroll
        for (int i = 0; i < DK_VEC; ++i) {
            q_priv[i] = convert_float4(q_ptr[i]);
        }
    }

    float4 o_acc[DV_VEC];
    #pragma unroll
    for (int i = 0; i < DV_VEC; ++i) o_acc[i] = (float4)(0.0f);
    float m_i = -3.0e38f;
    float l_i = 0.0f;

    __local half4 l_k[BLOCK_N][DK_VEC];
    __local half4 l_v[BLOCK_N][DV_VEC];

    for (int k_start = 0; k_start < n_kv; k_start += BLOCK_N) {
        for (int i = tid; i < BLOCK_N * DK_VEC; i += WG_SIZE) {
            const int row = i / DK_VEC;
            const int col = i % DK_VEC;
            const int k_row = k_start + row;
            l_k[row][col] = (k_row < n_kv) ? k_base[(size_t)k_row * DK_VEC + col] : (half4)(0.0f);
            l_v[row][col] = (k_row < n_kv) ? v_base[(size_t)k_row * DV_VEC + col] : (half4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (my_query_row >= n_q) {
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        for (int j = 0; j < BLOCK_N; j += 4) {
            const int k_row0 = k_start + j + 0;
            const int k_row1 = k_start + j + 1;
            const int k_row2 = k_start + j + 2;
            const int k_row3 = k_start + j + 3;

            float4 dot0 = (float4)(0.0f);
            float4 dot1 = (float4)(0.0f);
            float4 dot2 = (float4)(0.0f);
            float4 dot3 = (float4)(0.0f);
            #pragma unroll
            for (int k = 0; k < DK_VEC; ++k) {
                const float4 qk = q_priv[k];
                dot0 = mad(qk, convert_float4(l_k[j + 0][k]), dot0);
                dot1 = mad(qk, convert_float4(l_k[j + 1][k]), dot1);
                dot2 = mad(qk, convert_float4(l_k[j + 2][k]), dot2);
                dot3 = mad(qk, convert_float4(l_k[j + 3][k]), dot3);
            }
            float s0 = (dot0.s0 + dot0.s1 + dot0.s2 + dot0.s3) * scale;
            float s1 = (dot1.s0 + dot1.s1 + dot1.s2 + dot1.s3) * scale;
            float s2 = (dot2.s0 + dot2.s1 + dot2.s2 + dot2.s3) * scale;
            float s3 = (dot3.s0 + dot3.s1 + dot3.s2 + dot3.s3) * scale;

            if (k_row0 >= n_kv) s0 = FA_M_INIT;
            if (k_row1 >= n_kv) s1 = FA_M_INIT;
            if (k_row2 >= n_kv) s2 = FA_M_INIT;
            if (k_row3 >= n_kv) s3 = FA_M_INIT;

            const float m_new = max(m_i, max(max(s0, s1), max(s2, s3)));
            const float scale_prev = native_exp(m_i - m_new);
            const float p0 = native_exp(s0 - m_new);
            const float p1 = native_exp(s1 - m_new);
            const float p2 = native_exp(s2 - m_new);
            const float p3 = native_exp(s3 - m_new);

            #pragma unroll
            for (int i = 0; i < DV_VEC; ++i) {
                o_acc[i] = mad(p3, convert_float4(l_v[j + 3][i]),
                           mad(p2, convert_float4(l_v[j + 2][i]),
                           mad(p1, convert_float4(l_v[j + 1][i]),
                           mad(p0, convert_float4(l_v[j + 0][i]),
                               o_acc[i] * scale_prev))));
            }
            l_i = l_i * scale_prev + p0 + p1 + p2 + p3;
            m_i = m_new;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (my_query_row < n_q && l_i > 0.0f) {
        const float inv_l = 1.0f / l_i;
        __global float4 * o_ptr = o_base + (size_t)my_query_row * DV_VEC;
        #pragma unroll
        for (int i = 0; i < DV_VEC; ++i) {
            o_ptr[i] = o_acc[i] * inv_l;
        }
    }
}
