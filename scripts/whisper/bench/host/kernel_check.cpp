// Single-op numeric + timing check: Q5_0 matmul on Vulkan vs the CPU backend.
// Linked dynamically against libhearth_whisper_vulkan.so so LD_LIBRARY_PATH can
// switch between baseline/candidate DSOs. Prints one JSON line to stdout.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<float> gen(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (float)((int32_t)(s >> 8) % 20001 - 10000) / 10000.0f;
    }
    return v;
}

struct Result {
    std::vector<float> out;
    double ms;
};

static Result run_backend(bool vulkan, int M, int N, int K,
                          const std::vector<uint8_t>& w_q5, const std::vector<float>& b,
                          int iters) {
    ggml_init_params p = { 64 * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(p);
    if (!ctx) throw std::runtime_error("ggml_init failed");
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, K, M);
    ggml_tensor* tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor* c = ggml_mul_mat(ctx, a, tb);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    ggml_backend_t be = vulkan ? ggml_backend_vk_init(0) : ggml_backend_cpu_init();
    if (!be) throw std::runtime_error("backend init failed");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_backend_free(be);
        ggml_free(ctx);
        throw std::runtime_error("buffer allocation failed");
    }
    ggml_backend_tensor_set(a, w_q5.data(), 0, w_q5.size());
    ggml_backend_tensor_set(tb, b.data(), 0, b.size() * sizeof(float));

    // Warm up (pipeline creation, buffer setup) before timing.
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("warmup graph_compute failed");
    ggml_backend_synchronize(be);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph_compute failed");
    }
    ggml_backend_synchronize(be);
    auto t1 = std::chrono::steady_clock::now();

    std::vector<float> out((size_t)M * N);
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return {out, std::chrono::duration<double, std::milli>(t1 - t0).count() / iters};
}

int main(int argc, char** argv) {
    try {
        bool json = true;
        int M = 1024, N = 32, K = 1024;
        int cpu_iters = 3, gpu_iters = 20;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--human") json = false;
            else if (arg == "--m" && i + 1 < argc) M = std::stoi(argv[++i]);
            else if (arg == "--n" && i + 1 < argc) N = std::stoi(argv[++i]);
            else if (arg == "--k" && i + 1 < argc) K = std::stoi(argv[++i]);
        }
        if (K % 32 != 0) throw std::runtime_error("K must be a multiple of Q5_0 block size 32");

        std::vector<float> w = gen((size_t)M * K, 0x1234abcd);
        std::vector<float> b = gen((size_t)K * N, 0x8765beef);
        std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q5_0, K) * (size_t)M);
        ggml_quantize_init(GGML_TYPE_Q5_0);
        ggml_quantize_chunk(GGML_TYPE_Q5_0, w.data(), wq.data(), 0, M, K, nullptr);

        Result cpu = run_backend(false, M, N, K, wq, b, cpu_iters);
        Result gpu = run_backend(true, M, N, K, wq, b, gpu_iters);

        double dot = 0, nc = 0, ng = 0, l2 = 0, maxabs = 0;
        bool nan = false;
        for (size_t i = 0; i < cpu.out.size(); ++i) {
            double x = cpu.out[i], y = gpu.out[i];
            if (!std::isfinite(y)) nan = true;
            dot += x * y;
            nc += x * x;
            ng += y * y;
            double d = x - y;
            l2 += d * d;
            maxabs = std::max(maxabs, std::fabs(d));
        }
        double cosine = dot / std::sqrt(nc * ng);
        double l2rel = std::sqrt(l2 / nc);
        // Same tolerance documented in the r5 plan: cosine >= 0.9999 OR
        // relative L2 <= 1e-3 (Q5_0 Vulkan may use f16 accumulation, so L2 is
        // reported alongside cosine; either criterion is accepted).
        const double mincos = 0.9999;
        const double maxl2 = 1e-3;
        bool cosine_ok = !nan && cosine >= mincos;
        bool l2_ok = !nan && l2rel <= maxl2;
        bool passed = cosine_ok || l2_ok;

        if (json) {
            std::printf(
                "{\"name\":\"q5_0_mul_mat\",\"backend\":\"vulkan\",\"dtype\":\"q5_0\","
                "\"shape\":{\"M\":%d,\"N\":%d,\"K\":%d},"
                "\"cosine\":%.9f,\"l2Rel\":%.9g,\"maxAbs\":%.9g,\"nan\":%s,"
                "\"cpuMs\":%.4f,\"gpuMs\":%.4f,\"cpuIters\":%d,\"gpuIters\":%d,"
                "\"minCosine\":%.6f,\"maxL2Rel\":%.6g,\"cosineOk\":%s,\"l2Ok\":%s,"
                "\"toleranceRule\":\"cosine>=0.9999 or l2Rel<=1e-3\",\"passed\":%s}\n",
                M, N, K, cosine, l2rel, maxabs, nan ? "true" : "false",
                cpu.ms, gpu.ms, cpu_iters, gpu_iters, mincos, maxl2,
                cosine_ok ? "true" : "false", l2_ok ? "true" : "false",
                passed ? "true" : "false");
        } else {
            std::printf("q5_0_mul_mat M=%d N=%d K=%d cosine=%.9f l2Rel=%.3g maxAbs=%.3g "
                        "cpuMs=%.4f gpuMs=%.4f cosineOk=%d l2Ok=%d passed=%d\n",
                        M, N, K, cosine, l2rel, maxabs, cpu.ms, gpu.ms,
                        cosine_ok ? 1 : 0, l2_ok ? 1 : 0, passed ? 1 : 0);
        }
        return passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "kernel_check error: %s\n", e.what());
        return 2;
    }
}
