// Lab 3: streaming weight read + unpack (Q5_0) vs pre-dequantized f16 on RTX.
#include "vk_min.hpp"
#include <chrono>
#include <cmath>

static uint16_t f16_of_int(int v) {
    if (v == 0) return 0;
    uint16_t sign = v < 0 ? 0x8000u : 0u;
    uint32_t a = (uint32_t)(v < 0 ? -v : v);
    int e = 0;
    while ((1u << (e + 1)) <= a) ++e;
    uint32_t mant = (a << (10 - e)) & 0x3FFu;
    return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | mant);
}

struct RunResult { double ms; double sum; };

static RunResult run_kernel(VkApp& vk, const char* name, const char* spv, Buf& weights,
                            uint32_t blocks, uint32_t out_count, size_t weight_bytes,
                            int reps, int submits) {
    Pipe p = create_pipeline(vk, spv, 2, 0);
    Buf out = create_buffer(vk, (VkDeviceSize)out_count * sizeof(float),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet ds = make_descriptors(vk, p, {&weights, &out}, pool);
    VkCommandBuffer cmd = alloc_cmd(vk);
    begin_cmd(cmd, false);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    for (int i = 0; i < reps; ++i) vkCmdDispatch(cmd, blocks / 64, 1, 1);
    vk_check(vkEndCommandBuffer(cmd), "end");

    // Warmup
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "submit");
    vk_check(vkQueueWaitIdle(vk.queue), "wait");

    double best = 1e30;
    for (int s = 0; s < submits; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "submit");
        vk_check(vkQueueWaitIdle(vk.queue), "wait");
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double ms = best / reps;
    std::vector<float> host(out_count);
    download(vk, out, host.data(), (VkDeviceSize)out_count * sizeof(float));
    double sum = 0.0;
    for (float x : host) sum += x;
    double gbs = (double)weight_bytes * reps / (best * 1e6);
    std::printf("{\"lab\":\"dequant-vs-f16\",\"kernel\":\"%s\",\"weightBytes\":%zu,"
                "\"ms\":%.5f,\"readGBps\":%.2f,\"sum\":%.1f}\n",
                name, weight_bytes, ms, gbs, sum);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &cmd);
    vkDestroyDescriptorPool(vk.device, pool, nullptr);
    destroy_buffer(vk, out);
    destroy_pipeline(vk, p);
    return {ms, sum};
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: dequant_lab gemv_q5_0.spv gemv_f16.spv\n"); return 2; }
    VkApp vk;
    vk.init();
    const uint32_t M = 4096, K = 1024;
    const uint32_t blocks = M * K / 32;      // 131072
    const uint32_t groups = blocks / 64;     // 2048
    std::vector<uint32_t> q5((size_t)blocks * 6, 0);  // padded 24 B/block
    std::vector<uint32_t> f16((size_t)blocks * 16, 0); // 64 B/block
    uint32_t s = 0xdeadbeefu;
    for (uint32_t b = 0; b < blocks; ++b) {
        int vals[32];
        for (int j = 0; j < 32; ++j) {
            s = s * 1664525u + 1013904223u;
            vals[j] = (int)((s >> 8) % 32u) - 16; // -16..15
        }
        uint32_t qh = 0, qs[4] = {0, 0, 0, 0};
        for (int j = 0; j < 16; ++j) {
            uint32_t c0 = (uint32_t)(vals[j] + 16);
            uint32_t c1 = (uint32_t)(vals[j + 16] + 16);
            uint32_t byte_idx = (uint32_t)j >> 2;
            uint32_t byte_shift = ((uint32_t)j & 3u) * 8u;
            qs[byte_idx] |= (c0 & 0xFu) << byte_shift;
            qs[byte_idx] |= (c1 & 0xFu) << (byte_shift + 4u);
            qh |= ((c0 >> 4) & 1u) << j;
            qh |= ((c1 >> 4) & 1u) << (j + 16);
        }
        size_t bo = (size_t)b * 6;
        q5[bo + 0] = 0x3C00u; // fp16 1.0
        q5[bo + 1] = qh;
        q5[bo + 2] = qs[0]; q5[bo + 3] = qs[1];
        q5[bo + 4] = qs[2]; q5[bo + 5] = qs[3];
        size_t fo = (size_t)b * 16;
        for (int j = 0; j < 16; ++j) {
            uint16_t lo = f16_of_int(vals[2 * j]);
            uint16_t hi = f16_of_int(vals[2 * j + 1]);
            f16[fo + j] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
    }
    size_t q5_bytes = q5.size() * 4, f16_bytes = f16.size() * 4;
    Buf bq = create_buffer(vk, q5_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf bf = create_buffer(vk, f16_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(vk, bq, q5.data(), q5_bytes);
    upload(vk, bf, f16.data(), f16_bytes);
    const int reps = 100, submits = 3;
    RunResult rq = run_kernel(vk, "q5_0_stream", argv[1], bq, blocks, groups, q5_bytes, reps, submits);
    RunResult rf = run_kernel(vk, "f16_stream", argv[2], bf, blocks, groups, f16_bytes, reps, submits);
    double rel = std::fabs(rq.sum - rf.sum) / std::max(1.0, std::fabs(rf.sum));
    std::printf("{\"lab\":\"dequant-vs-f16\",\"q5Ms\":%.5f,\"f16Ms\":%.5f,\"speedup\":%.2f,"
                "\"q5Bytes\":%zu,\"f16Bytes\":%zu,\"byteRatio\":%.2f,\"sumRelDiff\":%.3g}\n",
                rq.ms, rf.ms, rf.ms / rq.ms, q5_bytes, f16_bytes,
                (double)f16_bytes / (double)q5_bytes, rel);
    destroy_buffer(vk, bq);
    destroy_buffer(vk, bf);
    vk.shutdown();
    return 0;
}
