// OpenCL capability dump + minimal SAXPY kernel probe.
// Runs ONLY on the target Adreno device (never on host/Intel iGPU).
#define CL_TARGET_OPENCL_VERSION 300
#include "cl_api.h"

#include <math.h>
#include <stdint.h>
#include <time.h>
#include <vector>
#include <algorithm>

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static std::string dev_str(const ClApi & api, cl_device_id dev, cl_device_info what) {
    size_t sz = 0;
    if (api.GetDeviceInfo(dev, what, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return "<n/a>";
    std::vector<char> buf(sz + 1, 0);
    if (api.GetDeviceInfo(dev, what, sz, buf.data(), nullptr) != CL_SUCCESS) return "<err>";
    return std::string(buf.data());
}

template <typename T>
static bool dev_val(const ClApi & api, cl_device_id dev, cl_device_info what, T & out) {
    size_t sz = 0;
    if (api.GetDeviceInfo(dev, what, sizeof(T), &out, &sz) != CL_SUCCESS) return false;
    return true;
}

static std::string platform_str(const ClApi & api, cl_platform_id p, cl_platform_info what) {
    size_t sz = 0;
    if (api.GetPlatformInfo(p, what, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return "<n/a>";
    std::vector<char> buf(sz + 1, 0);
    if (api.GetPlatformInfo(p, what, sz, buf.data(), nullptr) != CL_SUCCESS) return "<err>";
    return std::string(buf.data());
}

static const char * SAXPY_SRC = R"CLC(
__kernel void saxpy(__global const float * x, __global const float * y, __global float * out, const float a) {
    const int i = (int)get_global_id(0);
    out[i] = a * x[i] + y[i];
}
)CLC";

int main(int argc, char ** argv) {
    (void)argc; (void)argv;
    printf("=== OpenCL probe (Adreno 730 only) ===\n");
    ClApi api;
    std::string load_err;
    const char * candidates[] = {
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/lib64/libOpenCL.so",
    };
    bool loaded = false;
    for (const char * path : candidates) {
        printf("dlopen(\"%s\") ... ", path);
        if (cl_api_load(api, path, load_err)) {
            printf("OK\n");
            loaded = true;
            break;
        } else {
            printf("FAIL: %s\n", load_err.c_str());
        }
    }
    if (!loaded) {
        fprintf(stderr, "FATAL: could not load OpenCL library\n");
        return 2;
    }

    cl_uint nplat = 0;
    cl_int e = api.GetPlatformIDs(0, nullptr, &nplat);
    printf("clGetPlatformIDs: err=%d (%s) nplat=%u\n", (int)e, cl_err_str(e), nplat);
    if (e != CL_SUCCESS || nplat == 0) return 3;
    std::vector<cl_platform_id> plats(nplat);
    CL_CHK(api, api.GetPlatformIDs(nplat, plats.data(), nullptr));

    std::vector<cl_device_id> all_devs;
    for (cl_uint pi = 0; pi < nplat; ++pi) {
        printf("\n--- Platform %u ---\n", pi);
        printf("name:       %s\n", platform_str(api, plats[pi], CL_PLATFORM_NAME).c_str());
        printf("vendor:     %s\n", platform_str(api, plats[pi], CL_PLATFORM_VENDOR).c_str());
        printf("version:    %s\n", platform_str(api, plats[pi], CL_PLATFORM_VERSION).c_str());
        printf("profile:    %s\n", platform_str(api, plats[pi], CL_PLATFORM_PROFILE).c_str());
        printf("extensions: %s\n", platform_str(api, plats[pi], CL_PLATFORM_EXTENSIONS).c_str());

        cl_uint ndev = 0;
        e = api.GetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 0, nullptr, &ndev);
        printf("clGetDeviceIDs: err=%d (%s) ndev=%u\n", (int)e, cl_err_str(e), ndev);
        if (e == CL_SUCCESS && ndev > 0) {
            std::vector<cl_device_id> devs(ndev);
            api.GetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, ndev, devs.data(), nullptr);
            for (auto d : devs) all_devs.push_back(d);
        }
    }
    if (all_devs.empty()) {
        fprintf(stderr, "No OpenCL devices\n");
        return 4;
    }

    cl_device_id dev = all_devs[0];
    printf("\n=== Device 0 capability dump ===\n");
    printf("CL_DEVICE_NAME:                    %s\n", dev_str(api, dev, CL_DEVICE_NAME).c_str());
    printf("CL_DEVICE_VENDOR:                  %s\n", dev_str(api, dev, CL_DEVICE_VENDOR).c_str());
    printf("CL_DEVICE_VERSION:                 %s\n", dev_str(api, dev, CL_DEVICE_VERSION).c_str());
    printf("CL_DRIVER_VERSION:                 %s\n", dev_str(api, dev, CL_DRIVER_VERSION).c_str());
    printf("CL_DEVICE_OPENCL_C_VERSION:        %s\n", dev_str(api, dev, CL_DEVICE_OPENCL_C_VERSION).c_str());
    printf("CL_DEVICE_PROFILE:                 %s\n", dev_str(api, dev, CL_DEVICE_PROFILE).c_str());
    printf("CL_DEVICE_EXTENSIONS:\n%s\n", dev_str(api, dev, CL_DEVICE_EXTENSIONS).c_str());

    cl_device_type dtype = 0; dev_val(api, dev, CL_DEVICE_TYPE, dtype);
    cl_uint cu = 0; dev_val(api, dev, CL_DEVICE_MAX_COMPUTE_UNITS, cu);
    cl_uint clk = 0; dev_val(api, dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, clk);
    cl_uint addr_bits = 0; dev_val(api, dev, CL_DEVICE_ADDRESS_BITS, addr_bits);
    cl_bool little = 0; dev_val(api, dev, CL_DEVICE_ENDIAN_LITTLE, little);
    cl_bool avail = 0; dev_val(api, dev, CL_DEVICE_AVAILABLE, avail);
    cl_bool compiler = 0; dev_val(api, dev, CL_DEVICE_COMPILER_AVAILABLE, compiler);
    cl_bool img_support = 0; dev_val(api, dev, CL_DEVICE_IMAGE_SUPPORT, img_support);
    cl_ulong global_mem = 0; dev_val(api, dev, CL_DEVICE_GLOBAL_MEM_SIZE, global_mem);
    cl_ulong local_mem = 0; dev_val(api, dev, CL_DEVICE_LOCAL_MEM_SIZE, local_mem);
    cl_device_local_mem_type local_type = 0; dev_val(api, dev, CL_DEVICE_LOCAL_MEM_TYPE, local_type);
    cl_ulong max_alloc = 0; dev_val(api, dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, max_alloc);
    cl_uint base_align = 0; dev_val(api, dev, CL_DEVICE_MEM_BASE_ADDR_ALIGN, base_align);
    size_t max_wg = 0; dev_val(api, dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, max_wg);
    cl_uint max_dims = 0; dev_val(api, dev, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, max_dims);
    std::vector<size_t> wi_sizes(max_dims ? max_dims : 3, 0);
    size_t wi_sz_ret = 0;
    api.GetDeviceInfo(dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, wi_sizes.size() * sizeof(size_t), wi_sizes.data(), &wi_sz_ret);
    cl_bool unified = 0; bool has_unified = dev_val(api, dev, CL_DEVICE_HOST_UNIFIED_MEMORY, unified);
    cl_uint fp32_w = 0; dev_val(api, dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT, fp32_w);
    cl_uint fp16_w = 0; dev_val(api, dev, CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF, fp16_w);
    cl_ulong svm = 0; bool has_svm = dev_val(api, dev, CL_DEVICE_SVM_CAPABILITIES, svm);
    cl_bool non_uniform = 0; bool has_nonuniform = dev_val(api, dev, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, non_uniform);

    printf("CL_DEVICE_TYPE:                    0x%llx (%s)\n", (unsigned long long)dtype,
           (dtype & CL_DEVICE_TYPE_GPU) ? "GPU" : (dtype & CL_DEVICE_TYPE_CPU) ? "CPU" : "other");
    printf("CL_DEVICE_MAX_COMPUTE_UNITS:       %u\n", cu);
    printf("CL_DEVICE_MAX_CLOCK_FREQUENCY:     %u MHz\n", clk);
    printf("CL_DEVICE_ADDRESS_BITS:            %u\n", addr_bits);
    printf("CL_DEVICE_ENDIAN_LITTLE:           %d\n", (int)little);
    printf("CL_DEVICE_AVAILABLE:               %d\n", (int)avail);
    printf("CL_DEVICE_COMPILER_AVAILABLE:      %d\n", (int)compiler);
    printf("CL_DEVICE_IMAGE_SUPPORT:           %d\n", (int)img_support);
    printf("CL_DEVICE_GLOBAL_MEM_SIZE:         %.2f MB\n", global_mem / 1048576.0);
    printf("CL_DEVICE_MAX_MEM_ALLOC_SIZE:      %.2f MB\n", max_alloc / 1048576.0);
    printf("CL_DEVICE_LOCAL_MEM_SIZE:          %llu bytes (%.1f KB)\n", (unsigned long long)local_mem, local_mem / 1024.0);
    printf("CL_DEVICE_LOCAL_MEM_TYPE:          %s\n", local_type == CL_LOCAL ? "CL_LOCAL" : "CL_GLOBAL");
    printf("CL_DEVICE_MEM_BASE_ADDR_ALIGN:     %u bits\n", base_align);
    printf("CL_DEVICE_MAX_WORK_GROUP_SIZE:     %zu\n", max_wg);
    printf("CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS:%u\n", max_dims);
    printf("CL_DEVICE_MAX_WORK_ITEM_SIZES:     ");
    for (size_t s : wi_sizes) printf("%zu ", s);
    printf("\n");
    printf("CL_DEVICE_HOST_UNIFIED_MEMORY:     %s\n", has_unified ? (unified ? "1" : "0") : "<n/a>");
    printf("CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT/HALF: %u / %u\n", fp32_w, fp16_w);
    printf("CL_DEVICE_SVM_CAPABILITIES:        %s 0x%llx\n", has_svm ? "ok" : "<n/a>", (unsigned long long)svm);
    printf("CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: %s\n", has_nonuniform ? (non_uniform ? "1" : "0") : "<n/a>");

    // Subgroup info if available (OpenCL 2.1+)
#ifdef CL_DEVICE_MAX_NUM_SUB_GROUPS
    cl_uint max_sg = 0;
    if (dev_val(api, dev, CL_DEVICE_MAX_NUM_SUB_GROUPS, max_sg)) printf("CL_DEVICE_MAX_NUM_SUB_GROUPS:      %u\n", max_sg);
#endif
#ifdef CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS
    cl_bool sg_ifp = 0;
    if (dev_val(api, dev, CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS, sg_ifp)) printf("CL_DEVICE_SUB_GROUP_IFP:           %d\n", (int)sg_ifp);
#endif

    // Create context + profiling queue
    cl_int err = CL_SUCCESS;
    cl_context ctx = api.CreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx) { fprintf(stderr, "clCreateContext failed: %d (%s)\n", (int)err, cl_err_str(err)); return 5; }
    cl_command_queue queue = api.CreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    if (!queue) { fprintf(stderr, "clCreateCommandQueue failed: %d (%s)\n", (int)err, cl_err_str(err)); return 5; }

    // Compile saxpy
    const char * src = SAXPY_SRC;
    double t0 = now_ms();
    cl_program prog = api.CreateProgramWithSource(ctx, 1, &src, nullptr, &err);
    if (!prog) { fprintf(stderr, "clCreateProgramWithSource failed: %d\n", (int)err); return 6; }
    err = api.BuildProgram(prog, 1, &dev, "-cl-std=CL2.0", nullptr, nullptr);
    double compile_ms = now_ms() - t0;
    printf("\n=== SAXPY build ===\n");
    printf("clBuildProgram: err=%d (%s), compile_ms=%.3f\n", (int)err, cl_err_str(err), compile_ms);
    {
        size_t log_sz = 0;
        api.GetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::vector<char> log(log_sz + 1, 0);
        if (log_sz) api.GetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        printf("--- build log (%zu bytes) ---\n%s\n--- end build log ---\n", log_sz, log.data());
    }
    if (err != CL_SUCCESS) {
        printf("SAXPY failed to build; aborting timing.\n");
        api.ReleaseProgram(prog);
        api.ReleaseCommandQueue(queue);
        api.ReleaseContext(ctx);
        return 7;
    }

    cl_kernel kern = api.CreateKernel(prog, "saxpy", &err);
    if (!kern) { fprintf(stderr, "clCreateKernel failed: %d\n", (int)err); return 8; }
    {
        size_t k_wg = 0, k_pref = 0;
        api.GetKernelWorkGroupInfo(kern, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(k_wg), &k_wg, nullptr);
        api.GetKernelWorkGroupInfo(kern, dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(k_pref), &k_pref, nullptr);
        printf("kernel saxpy: max_wg=%zu preferred_wg_multiple=%zu\n", k_wg, k_pref);
    }

    // Data
    const unsigned N = 1u << 20; // 1M elements = 4 MB per buffer
    const float a = 2.5f;
    std::vector<float> hx(N), hy(N), hout(N), href(N);
    for (unsigned i = 0; i < N; ++i) {
        hx[i] = (float)((int)(i * 2654435761u % 1000) - 500) / 250.0f;
        hy[i] = (float)((int)(i * 40503u % 1000) - 500) / 500.0f;
        href[i] = a * hx[i] + hy[i];
    }
    cl_mem bx = api.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * sizeof(float), hx.data(), &err);
    cl_mem by = api.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N * sizeof(float), hy.data(), &err);
    cl_mem bo = api.CreateBuffer(ctx, CL_MEM_WRITE_ONLY, N * sizeof(float), nullptr, &err);
    if (!bx || !by || !bo) { fprintf(stderr, "buffer alloc failed\n"); return 9; }

    size_t local = 256;
    size_t global = (N + local - 1) / local * local;
    CL_CHK(api, api.SetKernelArg(kern, 0, sizeof(cl_mem), &bx));
    CL_CHK(api, api.SetKernelArg(kern, 1, sizeof(cl_mem), &by));
    CL_CHK(api, api.SetKernelArg(kern, 2, sizeof(cl_mem), &bo));
    CL_CHK(api, api.SetKernelArg(kern, 3, sizeof(float), &a));

    // Correctness
    CL_CHK(api, api.EnqueueNDRangeKernel(queue, kern, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    CL_CHK(api, api.EnqueueReadBuffer(queue, bo, CL_TRUE, 0, N * sizeof(float), hout.data(), 0, nullptr, nullptr));
    CL_CHK(api, api.Finish(queue));
    double max_err = 0.0;
    for (unsigned i = 0; i < N; ++i) {
        double d = fabs((double)hout[i] - (double)href[i]);
        if (d > max_err) max_err = d;
    }
    printf("saxpy correctness: N=%u local=%zu global=%zu max_abs_err=%.3e\n", N, local, global, max_err);

    // Timing: wall over 50 launches + per-event kernel times
    const int ITERS = 50;
    for (int i = 0; i < 5; ++i) {
        CL_CHK(api, api.EnqueueNDRangeKernel(queue, kern, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    }
    CL_CHK(api, api.Finish(queue));

    std::vector<cl_event> events(ITERS);
    double tw0 = now_ms();
    for (int i = 0; i < ITERS; ++i) {
        CL_CHK(api, api.EnqueueNDRangeKernel(queue, kern, 1, nullptr, &global, &local, 0, nullptr, &events[i]));
    }
    CL_CHK(api, api.Finish(queue));
    double wall_ms = now_ms() - tw0;

    std::vector<double> kus;
    for (int i = 0; i < ITERS; ++i) {
        cl_ulong t_start = 0, t_end = 0;
        api.GetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_START, sizeof(t_start), &t_start, nullptr);
        api.GetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_END, sizeof(t_end), &t_end, nullptr);
        kus.push_back((t_end - t_start) / 1000.0);
        api.ReleaseEvent(events[i]);
    }
    std::sort(kus.begin(), kus.end());
    double median_us = kus[ITERS / 2];
    double mean_us = 0;
    for (double v : kus) mean_us += v;
    mean_us /= ITERS;
    // SAXPY bytes: read x, y (4 MB each) + write out (4 MB) = 12 MB per launch
    double bw_gbs = (double)N * 3.0 * sizeof(float) / (median_us * 1e-6) / 1e9;
    printf("saxpy timing: iters=%d wall_total_ms=%.3f wall_per_launch_us=%.2f kernel_median_us=%.2f kernel_mean_us=%.2f min_us=%.2f max_us=%.2f effective_bw_GBps=%.1f\n",
           ITERS, wall_ms, wall_ms * 1000.0 / ITERS, median_us, mean_us, kus.front(), kus.back(), bw_gbs);

    // 3 outer repeats for stability
    printf("saxpy repeats (median kernel us):");
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<double> v;
        for (int i = 0; i < 20; ++i) {
            cl_event ev = nullptr;
            CL_CHK(api, api.EnqueueNDRangeKernel(queue, kern, 1, nullptr, &global, &local, 0, nullptr, &ev));
            CL_CHK(api, api.Finish(queue));
            cl_ulong ts = 0, te = 0;
            api.GetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(ts), &ts, nullptr);
            api.GetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(te), &te, nullptr);
            v.push_back((te - ts) / 1000.0);
            api.ReleaseEvent(ev);
        }
        std::sort(v.begin(), v.end());
        printf(" %.2f", v[v.size() / 2]);
    }
    printf("\n");

    api.ReleaseMemObject(bx);
    api.ReleaseMemObject(by);
    api.ReleaseMemObject(bo);
    api.ReleaseKernel(kern);
    api.ReleaseProgram(prog);
    api.ReleaseCommandQueue(queue);
    api.ReleaseContext(ctx);
    printf("\n=== probe done ===\n");
    return 0;
}
