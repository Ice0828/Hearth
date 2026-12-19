// Host CPU f32 reference + accuracy validator for cl_bench dumps.
// Reads the deterministic inputs from common.h (same seeds as the device),
// computes reference in float, compares against the device output binary.
// Build: g++ -std=c++17 -O3 -march=native -fopenmp host_validate.cpp -o host_validate
#include "common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>

static int read_bin(const char * path, std::vector<float> & out) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz % 4 != 0) { fprintf(stderr, "size %ld not multiple of 4\n", sz); fclose(f); return 1; }
    out.resize((size_t)sz / 4);
    size_t got = fread(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    if (got != out.size()) { fprintf(stderr, "short read\n"); return 1; }
    return 0;
}

static int compare_and_report(const char * tag, const std::vector<float> & ref, const std::vector<float> & dev) {
    if (ref.size() != dev.size()) {
        fprintf(stderr, "size mismatch ref=%zu dev=%zu\n", ref.size(), dev.size());
        return 1;
    }
    double sum_ref2 = 0, sum_dev2 = 0, sum_dot = 0, sum_diff2 = 0;
    double max_abs = 0, max_ref = 0;
    size_t nonfinite = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = dev[i];
        if (!isfinite(d)) nonfinite++;
        sum_ref2 += r * r;
        sum_dev2 += d * d;
        sum_dot += r * d;
        const double diff = d - r;
        sum_diff2 += diff * diff;
        if (fabs(diff) > max_abs) max_abs = fabs(diff);
        if (fabs(r) > max_ref) max_ref = fabs(r);
    }
    const double cos = sum_dot / (sqrt(sum_ref2) * sqrt(sum_dev2) + 1e-30);
    const double l2_rel = sqrt(sum_diff2) / (sqrt(sum_ref2) + 1e-30);
    const bool pass = (nonfinite == 0) && (cos >= 0.9999) && (l2_rel <= 1e-3);
    printf("VALIDATE %s n=%zu cosine=%.9f l2_rel=%.3e max_abs=%.3e max_ref=%.3e nonfinite=%zu %s\n",
           tag, ref.size(), cos, l2_rel, max_abs, max_ref, nonfinite, pass ? "PASS" : "FAIL");
    printf("JSON {\"tag\":\"%s\",\"n\":%zu,\"cosine\":%.9f,\"l2_rel\":%.6e,\"max_abs\":%.6e,\"nonfinite\":%zu,\"pass\":%s}\n",
           tag, ref.size(), cos, l2_rel, max_abs, nonfinite, pass ? "true" : "false");
    return pass ? 0 : 1;
}

static int validate_gemm(int m, int n, int k, const char * path) {
    if (k % 32 != 0) { fprintf(stderr, "k must be multiple of 32\n"); return 2; }
    std::vector<Q5_0Block> A;
    std::vector<float> B;
    gen_gemm_inputs(m, n, k, A, B);
    const int nblocks = k / 32;
    std::vector<float> A_deq((size_t)m * k);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            float blk[32];
            dequantize_q5_0_block(&A[(size_t)r * nblocks + b], blk);
            memcpy(&A_deq[(size_t)r * k + b * 32], blk, sizeof(blk));
        }
    }
    std::vector<float> ref((size_t)n * m, 0.0f);
    const int TB = 16;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int t0 = 0; t0 < n; t0 += TB) {
        for (int r0 = 0; r0 < m; r0 += TB) {
            float acc[TB][TB];
            for (int j = 0; j < TB; ++j) for (int i = 0; i < TB; ++i) acc[j][i] = 0.0f;
            for (int kk = 0; kk < k; ++kk) {
                float av[TB], bv[TB];
                for (int i = 0; i < TB; ++i) {
                    const int r = r0 + i;
                    av[i] = (r < m) ? A_deq[(size_t)r * k + kk] : 0.0f;
                }
                for (int j = 0; j < TB; ++j) {
                    const int t = t0 + j;
                    bv[j] = (t < n) ? B[(size_t)t * k + kk] : 0.0f;
                }
                for (int j = 0; j < TB; ++j) {
                    const int t = t0 + j;
                    if (t >= n) continue;
                    for (int i = 0; i < TB; ++i) {
                        const int r = r0 + i;
                        if (r < m) acc[j][i] = fmaf(av[i], bv[j], acc[j][i]);
                    }
                }
            }
            for (int j = 0; j < TB; ++j) {
                const int t = t0 + j;
                if (t >= n) continue;
                for (int i = 0; i < TB; ++i) {
                    const int r = r0 + i;
                    if (r < m) ref[(size_t)t * m + r] = acc[j][i];
                }
            }
        }
    }
    std::vector<float> dev;
    if (read_bin(path, dev)) return 2;
    char tag[128];
    snprintf(tag, sizeof(tag), "gemm_m%d_n%d_k%d", m, n, k);
    return compare_and_report(tag, ref, dev);
}

static int validate_fa(int n_q, int n_kv, int n_head, const char * path) {
    const int D = 64;
    std::vector<uint16_t> Qh, Kh, Vh;
    gen_fa_inputs(n_head, n_q, n_kv, D, Qh, Kh, Vh);
    std::vector<float> Qf(Qh.size()), Kf(Kh.size()), Vf(Vh.size());
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < Qh.size(); ++i) Qf[i] = fp16_to_fp32(Qh[i]);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < Kh.size(); ++i) { Kf[i] = fp16_to_fp32(Kh[i]); Vf[i] = fp16_to_fp32(Vh[i]); }
    std::vector<float> ref((size_t)n_head * n_q * D, 0.0f);
    const float scale = 1.0f / sqrtf((float)D);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int h = 0; h < n_head; ++h) {
        for (int i = 0; i < n_q; ++i) {
            std::vector<float> scores(n_kv);
            const float * qp = &Qf[((size_t)h * n_q + i) * D];
            for (int j = 0; j < n_kv; ++j) {
                const float * kp = &Kf[((size_t)h * n_kv + j) * D];
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot = fmaf(qp[d], kp[d], dot);
                scores[j] = dot * scale;
            }
            float mx = -1e38f;
            for (int j = 0; j < n_kv; ++j) if (scores[j] > mx) mx = scores[j];
            float lsum = 0.0f;
            for (int j = 0; j < n_kv; ++j) { scores[j] = expf(scores[j] - mx); lsum += scores[j]; }
            const float inv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
            float out[64];
            for (int d = 0; d < D; ++d) out[d] = 0.0f;
            for (int j = 0; j < n_kv; ++j) {
                const float p = scores[j] * inv;
                const float * vp = &Vf[((size_t)h * n_kv + j) * D];
                for (int d = 0; d < D; ++d) out[d] = fmaf(p, vp[d], out[d]);
            }
            float * dst = &ref[((size_t)h * n_q + i) * D];
            memcpy(dst, out, sizeof(out));
        }
    }
    std::vector<float> dev;
    if (read_bin(path, dev)) return 2;
    char tag[128];
    snprintf(tag, sizeof(tag), "fa_nq%d_nkv%d_h%d", n_q, n_kv, n_head);
    return compare_and_report(tag, ref, dev);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: host_validate gemm <m> <n> <k> <dump.bin> | fa <nq> <nkv> <head> <dump.bin>\n");
        return 2;
    }
    if (strcmp(argv[1], "gemm") == 0 && argc == 6) {
        return validate_gemm(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), argv[5]);
    }
    if (strcmp(argv[1], "fa") == 0 && argc == 6) {
        return validate_fa(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), argv[5]);
    }
    fprintf(stderr, "bad arguments\n");
    return 2;
}
