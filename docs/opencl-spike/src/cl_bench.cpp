// OpenCL Q5_0 GEMM + tiled FlashAttention f16 microbenchmark (Adreno only).
// Loads libOpenCL.so via dlopen (no link-time dependency), compiles kernels
// from source, checks them against a host CPU f32 reference (host_validate),
// and times them with cl_event profiling.
#define CL_TARGET_OPENCL_VERSION 300
#include "cl_api.h"
#include "common.h"
#include "kernels_embed.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <string>
#include <vector>
#include <algorithm>

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static const char * find_kernel(const char * name) {
    for (const auto & k : kEmbeddedKernels) {
        if (strcmp(k.name, name) == 0) return k.src;
    }
    return nullptr;
}

struct ClState {
    ClApi api;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_device_id dev = nullptr;
};

static int cl_init(ClState & s) {
    std::string load_err;
    if (!cl_api_load(s.api, "libOpenCL.so", load_err)) {
        // fallback to absolute path (shell namespace allowed in practice)
        if (!cl_api_load(s.api, "/vendor/lib64/libOpenCL.so", load_err)) {
            fprintf(stderr, "dlopen OpenCL failed: %s\n", load_err.c_str());
            return 1;
        }
    }
    cl_platform_id plat = nullptr;
    cl_uint nplat = 0;
    CL_CHK(s.api, s.api.GetPlatformIDs(1, &plat, &nplat));
    if (nplat == 0) { fprintf(stderr, "no OpenCL platform\n"); return 1; }
    cl_uint ndev = 0;
    CL_CHK(s.api, s.api.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev));
    if (ndev == 0) { fprintf(stderr, "no OpenCL GPU device\n"); return 1; }
    CL_CHK(s.api, s.api.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &s.dev, nullptr));
    cl_int err = CL_SUCCESS;
    s.ctx = s.api.CreateContext(nullptr, 1, &s.dev, nullptr, nullptr, &err);
    if (!s.ctx) { fprintf(stderr, "clCreateContext failed: %d\n", (int)err); return 1; }
    s.queue = s.api.CreateCommandQueue(s.ctx, s.dev, CL_QUEUE_PROFILING_ENABLE, &err);
    if (!s.queue) { fprintf(stderr, "clCreateCommandQueue failed: %d\n", (int)err); return 1; }
    char name[256] = {0};
    s.api.GetDeviceInfo(s.dev, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    char ver[256] = {0};
    s.api.GetDeviceInfo(s.dev, CL_DEVICE_VERSION, sizeof(ver), ver, nullptr);
    printf("device: %s (%s)\n", name, ver);
    return 0;
}

struct CompiledKernel {
    cl_program prog = nullptr;
    cl_kernel kern = nullptr;
    double compile_ms = 0;
    size_t max_wg = 0;
    size_t local_mem = 0;
    size_t pref_wg_mult = 0;
};

static int build_kernel(ClState & s, const char * file, const char * kname,
                        const std::string & opts, CompiledKernel & out) {
    const char * src = find_kernel(file);
    if (!src) { fprintf(stderr, "embedded kernel not found: %s\n", file); return 1; }
    cl_int err = CL_SUCCESS;
    const double t0 = now_ms();
    out.prog = s.api.CreateProgramWithSource(s.ctx, 1, &src, nullptr, &err);
    if (!out.prog) { fprintf(stderr, "CreateProgramWithSource err=%d\n", (int)err); return 1; }
    err = s.api.BuildProgram(out.prog, 1, &s.dev, opts.c_str(), nullptr, nullptr);
    out.compile_ms = now_ms() - t0;
    size_t log_sz = 0;
    s.api.GetProgramBuildInfo(out.prog, s.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
    std::vector<char> log(log_sz + 1, 0);
    if (log_sz) s.api.GetProgramBuildInfo(out.prog, s.dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
    printf("compile: file=%s kernel=%s opts=\"%s\" err=%d (%s) compile_ms=%.1f\n",
           file, kname, opts.c_str(), (int)err, cl_err_str(err), out.compile_ms);
    if (log_sz) {
        // Trim trailing whitespace for readability but print full log.
        printf("--- build log (%zu bytes) ---\n%s\n--- end build log ---\n", log_sz, log.data());
    }
    if (err != CL_SUCCESS) return 1;
    out.kern = s.api.CreateKernel(out.prog, kname, &err);
    if (!out.kern) { fprintf(stderr, "CreateKernel(%s) err=%d (%s)\n", kname, (int)err, cl_err_str(err)); return 1; }
    s.api.GetKernelWorkGroupInfo(out.kern, s.dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(out.max_wg), &out.max_wg, nullptr);
    s.api.GetKernelWorkGroupInfo(out.kern, s.dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(out.local_mem), &out.local_mem, nullptr);
    s.api.GetKernelWorkGroupInfo(out.kern, s.dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(out.pref_wg_mult), &out.pref_wg_mult, nullptr);
    printf("kernel info: max_wg=%zu local_mem=%zu pref_wg_multiple=%zu\n", out.max_wg, out.local_mem, out.pref_wg_mult);
    return 0;
}

static int run_gemm(ClState & s, const std::string & variant, int m, int n, int k, int iters, const char * dump_path) {
    struct Variant { const char * name; int bm; int bn; int tm; int tn; int half_local; int acc_half; int vec_load; };
    static const Variant variants[] = {
        {"v1", 64, 64, 4, 8, 0, 0, 0},
        {"v2", 64, 64, 4, 8, 1, 0, 0},
        {"v3", 64, 64, 4, 8, 1, 1, 0},
        {"v4", 64, 64, 4, 4, 0, 0, 0},
        {"v5", 64, 64, 4, 4, 1, 0, 0},
        {"v8", 64, 64, 4, 4, 1, 0, 1},
        {"v9", 64, 64, 4, 4, 0, 0, 1},
        {"v10", 64, 128, 4, 4, 1, 0, 1},
        {"v11", 64, 128, 4, 8, 1, 0, 1},
        {"v12", 128, 64, 8, 4, 1, 0, 0},
        {"v13", 64, 32, 4, 4, 1, 0, 1},
        {"v14", 128, 64, 4, 8, 1, 0, 1},
        {"v15", 128, 128, 4, 8, 1, 0, 1},
        {"v16", 64, 256, 4, 8, 1, 0, 1},
        {"v17", 128, 64, 4, 4, 1, 0, 1},
        {"v18", 128, 128, 4, 4, 1, 0, 1},
    };
    const Variant * v = nullptr;
    for (const auto & x : variants) if (variant == x.name) v = &x;
    if (!v) { fprintf(stderr, "unknown gemm variant %s\n", variant.c_str()); return 1; }
    if (k % 32 != 0) { fprintf(stderr, "k must be multiple of 32\n"); return 1; }
    const int nblocks = k / 32;
    const int wg = (v->bm / v->tm) * (v->bn / v->tn);
    char namebuf[64];
    snprintf(namebuf, sizeof(namebuf), "gemm_q5_0_%s", v->name);
    char opts[320];
    snprintf(opts, sizeof(opts), "-cl-std=CL2.0 -cl-mad-enable -D KERNEL_NAME=%s -D BM=%d -D BN=%d -D TM=%d -D TN=%d -D HALF_LOCAL=%d -D ACC_HALF=%d -D VEC_LOAD=%d",
             namebuf, v->bm, v->bn, v->tm, v->tn, v->half_local, v->acc_half, v->vec_load);

    CompiledKernel ck;
    if (build_kernel(s, "gemm_q5_0.cl", namebuf, opts, ck)) return 1;
    printf("gemm variant=%s m=%d n=%d k=%d bm=%d bn=%d tm=%d tn=%d half_local=%d acc_half=%d vec=%d wg=%d\n",
           v->name, m, n, k, v->bm, v->bn, v->tm, v->tn, v->half_local, v->acc_half, v->vec_load, wg);
    if ((int)ck.max_wg < wg) {
        printf("RESULT {\"kernel\":\"gemm\",\"variant\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"error\":\"max_wg=%zu < wg=%d\"}\n",
               v->name, m, n, k, ck.max_wg, wg);
        return 1;
    }

    std::vector<Q5_0Block> A;
    std::vector<float> B;
    gen_gemm_inputs(m, n, k, A, B);
    const size_t csz = (size_t)n * m;
    std::vector<float> C(csz, 0.0f);

    cl_int err = CL_SUCCESS;
    cl_mem dA = s.api.CreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, A.size() * sizeof(Q5_0Block), A.data(), &err);
    if (!dA) { fprintf(stderr, "CreateBuffer A err=%d\n", (int)err); return 1; }
    cl_mem dB = s.api.CreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, B.size() * sizeof(float), B.data(), &err);
    if (!dB) { fprintf(stderr, "CreateBuffer B err=%d\n", (int)err); return 1; }
    cl_mem dC = s.api.CreateBuffer(s.ctx, CL_MEM_WRITE_ONLY, csz * sizeof(float), nullptr, &err);
    if (!dC) { fprintf(stderr, "CreateBuffer C err=%d\n", (int)err); return 1; }

    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 0, sizeof(cl_mem), &dA));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 1, sizeof(cl_mem), &dB));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 2, sizeof(cl_mem), &dC));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 3, sizeof(int), &m));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 4, sizeof(int), &n));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 5, sizeof(int), &k));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 6, sizeof(int), &nblocks));

    const size_t ngx = ((size_t)m + v->bm - 1) / v->bm;
    const size_t ngy = ((size_t)n + v->bn - 1) / v->bn;
    const size_t global[2] = { ngx * (size_t)wg, ngy };
    const size_t local[2] = { (size_t)wg, 1 };

    // Warmup
    for (int i = 0; i < 2; ++i) {
        CL_CHK(s.api, s.api.EnqueueNDRangeKernel(s.queue, ck.kern, 2, nullptr, global, local, 0, nullptr, nullptr));
    }
    CL_CHK(s.api, s.api.Finish(s.queue));

    std::vector<cl_event> evs(iters, nullptr);
    const double tw0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        CL_CHK(s.api, s.api.EnqueueNDRangeKernel(s.queue, ck.kern, 2, nullptr, global, local, 0, nullptr, &evs[i]));
    }
    CL_CHK(s.api, s.api.Finish(s.queue));
    const double wall_ms = now_ms() - tw0;

    std::vector<double> ms;
    for (int i = 0; i < iters; ++i) {
        cl_ulong ts = 0, te = 0;
        s.api.GetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_START, sizeof(ts), &ts, nullptr);
        s.api.GetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_END, sizeof(te), &te, nullptr);
        ms.push_back((te - ts) / 1e6);
        s.api.ReleaseEvent(evs[i]);
    }
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    const double median_ms = sorted[sorted.size() / 2];
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    const double gflops = flops / (median_ms * 1e6);

    CL_CHK(s.api, s.api.EnqueueReadBuffer(s.queue, dC, CL_TRUE, 0, csz * sizeof(float), C.data(), 0, nullptr, nullptr));
    double checksum = 0.0;
    float maxabs = 0.0f;
    for (size_t i = 0; i < csz; ++i) { checksum += C[i]; if (fabsf(C[i]) > maxabs) maxabs = fabsf(C[i]); }

    if (dump_path) {
        FILE * f = fopen(dump_path, "wb");
        if (!f) { fprintf(stderr, "cannot open dump path %s\n", dump_path); return 1; }
        fwrite(C.data(), sizeof(float), csz, f);
        fclose(f);
        printf("dumped %zu floats to %s\n", csz, dump_path);
    }

    printf("RESULT {\"kernel\":\"gemm\",\"variant\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"iters\":%d,"
           "\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"wall_ms\":%.4f,\"gflops\":%.3f,"
           "\"compile_ms\":%.1f,\"wg\":%d,\"max_wg\":%zu,\"local_mem\":%zu,\"checksum\":%.6f,\"maxabs\":%.6f,"
           "\"flops\":%.0f}\n",
           v->name, m, n, k, iters, median_ms, sorted.front(), sorted.back(), wall_ms, gflops,
           ck.compile_ms, wg, ck.max_wg, ck.local_mem, checksum, maxabs, flops);

    s.api.ReleaseMemObject(dA);
    s.api.ReleaseMemObject(dB);
    s.api.ReleaseMemObject(dC);
    s.api.ReleaseKernel(ck.kern);
    s.api.ReleaseProgram(ck.prog);
    return 0;
}

static int run_fa(ClState & s, const std::string & variant, int n_q, int n_kv, int n_head, int iters, const char * dump_path) {
    int block_n = 32;
    if (variant == "v1") block_n = 32;
    else if (variant == "v2") block_n = 64;
    else { fprintf(stderr, "unknown fa variant %s\n", variant.c_str()); return 1; }
    char namebuf[64];
    snprintf(namebuf, sizeof(namebuf), "flash_attn_f16_%s", variant.c_str());
    char opts[256];
    snprintf(opts, sizeof(opts), "-cl-std=CL2.0 -cl-mad-enable -D KERNEL_NAME=%s -D BLOCK_N=%d", namebuf, block_n);

    CompiledKernel ck;
    if (build_kernel(s, "flash_attn_f16.cl", namebuf, opts, ck)) return 1;
    printf("fa variant=%s n_q=%d n_kv=%d n_head=%d block_m=64 block_n=%d\n", variant.c_str(), n_q, n_kv, n_head, block_n);
    if (ck.max_wg < 64) {
        printf("RESULT {\"kernel\":\"fa\",\"variant\":\"%s\",\"nq\":%d,\"nkv\":%d,\"head\":%d,\"error\":\"max_wg=%zu < 64\"}\n",
               variant.c_str(), n_q, n_kv, n_head, ck.max_wg);
        return 1;
    }

    const int D = 64;
    std::vector<uint16_t> Q, K, V;
    gen_fa_inputs(n_head, n_q, n_kv, D, Q, K, V);
    const size_t osz = (size_t)n_head * n_q * D;
    std::vector<float> O(osz, 0.0f);

    cl_int err = CL_SUCCESS;
    cl_mem dQ = s.api.CreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Q.size() * sizeof(uint16_t), Q.data(), &err);
    cl_mem dK = s.api.CreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, K.size() * sizeof(uint16_t), K.data(), &err);
    cl_mem dV = s.api.CreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, V.size() * sizeof(uint16_t), V.data(), &err);
    cl_mem dO = s.api.CreateBuffer(s.ctx, CL_MEM_WRITE_ONLY, osz * sizeof(float), nullptr, &err);
    if (!dQ || !dK || !dV || !dO) { fprintf(stderr, "CreateBuffer FA err=%d\n", (int)err); return 1; }

    float scale = 1.0f / sqrtf((float)D);
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 0, sizeof(cl_mem), &dQ));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 1, sizeof(cl_mem), &dK));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 2, sizeof(cl_mem), &dV));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 3, sizeof(cl_mem), &dO));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 4, sizeof(float), &scale));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 5, sizeof(int), &n_q));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 6, sizeof(int), &n_kv));
    CL_CHK(s.api, s.api.SetKernelArg(ck.kern, 7, sizeof(int), &n_head));

    const size_t grid_q = ((size_t)n_q + 63) / 64;
    const size_t global[2] = { grid_q * 64, (size_t)n_head };
    const size_t local[2] = { 64, 1 };

    for (int i = 0; i < 2; ++i) {
        CL_CHK(s.api, s.api.EnqueueNDRangeKernel(s.queue, ck.kern, 2, nullptr, global, local, 0, nullptr, nullptr));
    }
    CL_CHK(s.api, s.api.Finish(s.queue));

    std::vector<cl_event> evs(iters, nullptr);
    const double tw0 = now_ms();
    for (int i = 0; i < iters; ++i) {
        CL_CHK(s.api, s.api.EnqueueNDRangeKernel(s.queue, ck.kern, 2, nullptr, global, local, 0, nullptr, &evs[i]));
    }
    CL_CHK(s.api, s.api.Finish(s.queue));
    const double wall_ms = now_ms() - tw0;

    std::vector<double> ms;
    for (int i = 0; i < iters; ++i) {
        cl_ulong ts = 0, te = 0;
        s.api.GetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_START, sizeof(ts), &ts, nullptr);
        s.api.GetEventProfilingInfo(evs[i], CL_PROFILING_COMMAND_END, sizeof(te), &te, nullptr);
        ms.push_back((te - ts) / 1e6);
        s.api.ReleaseEvent(evs[i]);
    }
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    const double median_ms = sorted[sorted.size() / 2];
    const double flops = 4.0 * (double)n_head * (double)n_q * (double)n_kv * (double)D;
    const double gflops = flops / (median_ms * 1e6);

    CL_CHK(s.api, s.api.EnqueueReadBuffer(s.queue, dO, CL_TRUE, 0, osz * sizeof(float), O.data(), 0, nullptr, nullptr));
    double checksum = 0.0;
    float maxabs = 0.0f;
    for (size_t i = 0; i < osz; ++i) { checksum += O[i]; if (fabsf(O[i]) > maxabs) maxabs = fabsf(O[i]); }

    if (dump_path) {
        FILE * f = fopen(dump_path, "wb");
        if (!f) { fprintf(stderr, "cannot open dump path %s\n", dump_path); return 1; }
        fwrite(O.data(), sizeof(float), osz, f);
        fclose(f);
        printf("dumped %zu floats to %s\n", osz, dump_path);
    }

    printf("RESULT {\"kernel\":\"fa\",\"variant\":\"%s\",\"nq\":%d,\"nkv\":%d,\"head\":%d,\"block_n\":%d,\"iters\":%d,"
           "\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"wall_ms\":%.4f,\"gflops\":%.3f,"
           "\"compile_ms\":%.1f,\"max_wg\":%zu,\"local_mem\":%zu,\"checksum\":%.6f,\"maxabs\":%.6f,\"flops\":%.0f}\n",
           variant.c_str(), n_q, n_kv, n_head, block_n, iters, median_ms, sorted.front(), sorted.back(), wall_ms, gflops,
           ck.compile_ms, ck.max_wg, ck.local_mem, checksum, maxabs, flops);

    s.api.ReleaseMemObject(dQ);
    s.api.ReleaseMemObject(dK);
    s.api.ReleaseMemObject(dV);
    s.api.ReleaseMemObject(dO);
    s.api.ReleaseKernel(ck.kern);
    s.api.ReleaseProgram(ck.prog);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage:\n  cl_bench gemm <variant> <m> <n> <k> <iters> [dump.bin]\n"
                        "  cl_bench fa <variant> <nq> <nkv> <nhead> <iters> [dump.bin]\n");
        return 2;
    }
    ClState s;
    if (cl_init(s)) return 1;
    if (strcmp(argv[1], "gemm") == 0) {
        if (argc < 7) { fprintf(stderr, "gemm needs variant m n k iters [dump]\n"); return 2; }
        return run_gemm(s, argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argc > 7 ? argv[7] : nullptr);
    }
    if (strcmp(argv[1], "fa") == 0) {
        if (argc < 7) { fprintf(stderr, "fa needs variant nq nkv nhead iters [dump]\n"); return 2; }
        return run_fa(s, argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argc > 7 ? argv[7] : nullptr);
    }
    fprintf(stderr, "unknown subcommand %s\n", argv[1]);
    return 2;
}
