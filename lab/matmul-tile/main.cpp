// Lab 1: naive vs shared-memory tiled f32 matmul on Vulkan compute.
#include "vk_min.hpp"
#include <chrono>
#include <cmath>

struct Timing { double ms; };

static Timing time_kernel(VkApp& vk, Pipe& p, VkDescriptorSet ds, uint32_t gx, uint32_t gy,
                          const uint32_t pc[3], int repeats) {
    VkCommandBuffer cmd = alloc_cmd(vk);
    begin_cmd(cmd, false);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) * 3, pc);
    vkCmdDispatch(cmd, gx, gy, 1);
    vk_check(vkEndCommandBuffer(cmd), "end");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    // warmup
    for (int i = 0; i < 2; ++i) {
        vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "submit");
        vk_check(vkQueueWaitIdle(vk.queue), "wait");
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "submit");
        vk_check(vkQueueWaitIdle(vk.queue), "wait");
    }
    auto t1 = std::chrono::steady_clock::now();
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &cmd);
    return {std::chrono::duration<double, std::milli>(t1 - t0).count() / repeats};
}

static void run_one(VkApp& vk, const char* name, const char* spv, const std::vector<float>& A,
                    const std::vector<float>& B, const std::vector<float>& ref,
                    int M, int N, int K) {
    Pipe p = create_pipeline(vk, spv, 3, sizeof(uint32_t) * 3);
    Buf ba = create_buffer(vk, A.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf bb = create_buffer(vk, B.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf bc = create_buffer(vk, (size_t)M * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(vk, ba, A.data(), A.size() * 4);
    upload(vk, bb, B.data(), B.size() * 4);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet ds = make_descriptors(vk, p, {&ba, &bb, &bc}, pool);
    uint32_t pc[3] = {(uint32_t)M, (uint32_t)N, (uint32_t)K};
    uint32_t gx = (N + 15) / 16, gy = (M + 15) / 16;
    Timing t = time_kernel(vk, p, ds, gx, gy, pc, 20);
    std::vector<float> out((size_t)M * N);
    download(vk, bc, out.data(), out.size() * 4);
    double maxerr = 0.0, l2 = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        double d = (double)out[i] - (double)ref[i];
        maxerr = std::max(maxerr, std::fabs(d));
        l2 += d * d;
    }
    double l2rel = std::sqrt(l2 / (double)std::max<size_t>(1, out.size()));
    double gflops = 2.0 * M * N * K / (t.ms * 1e6);
    std::printf("{\"lab\":\"matmul-tile\",\"kernel\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,"
                "\"ms\":%.4f,\"gflops\":%.2f,\"maxErr\":%.6g,\"rmsErr\":%.6g}\n",
                name, M, N, K, t.ms, gflops, maxerr, l2rel);
    vkDestroyDescriptorPool(vk.device, pool, nullptr);
    destroy_buffer(vk, ba); destroy_buffer(vk, bb); destroy_buffer(vk, bc);
    destroy_pipeline(vk, p);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: matmul_lab naive.spv tiled.spv\n"); return 2; }
    VkApp vk;
    vk.init();
    const int M = 1024, N = 1024, K = 1024;
    std::vector<float> A((size_t)M * K), B((size_t)K * N), ref((size_t)M * N, 0.0f);
    uint32_t s = 0x12345678u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return ((int32_t)(s >> 8) % 2001 - 1000) / 1000.0f; };
    for (float& x : A) x = rnd();
    for (float& x : B) x = rnd();
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            float a = A[(size_t)i * K + k];
            for (int j = 0; j < N; ++j) ref[(size_t)i * N + j] += a * B[(size_t)k * N + j];
        }
    run_one(vk, "naive", argv[1], A, B, ref, M, N, K);
    run_one(vk, "tiled", argv[2], A, B, ref, M, N, K);
    vk.shutdown();
    return 0;
}
