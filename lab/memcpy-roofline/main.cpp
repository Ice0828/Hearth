// Lab 4: measure copy bandwidth (GB/s) and FP32 FMA throughput (GFLOPS), then
// compare with the roofline ridge point on the RTX 4060.
#include "vk_min.hpp"
#include <chrono>
#include <cmath>

static double time_submit_loop(VkApp& vk, VkCommandBuffer cmd, int submits) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < submits; ++i) {
        vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "submit");
        vk_check(vkQueueWaitIdle(vk.queue), "wait");
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / submits;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: roofline_lab fma.spv\n"); return 2; }
    VkApp vk;
    vk.init();

    // ---- Copy bandwidth: 256 MiB device-local buffer copied 10 times ----
    const VkDeviceSize copy_bytes = 256ull * 1024 * 1024;
    Buf src = create_buffer(vk, copy_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf dst = create_buffer(vk, copy_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const int copies = 10;
    VkCommandBuffer ccmd = alloc_cmd(vk);
    begin_cmd(ccmd, false);
    for (int i = 0; i < copies; ++i) {
        VkBufferCopy r{0, 0, copy_bytes};
        vkCmdCopyBuffer(ccmd, src.buffer, dst.buffer, 1, &r);
    }
    vk_check(vkEndCommandBuffer(ccmd), "end copy");
    time_submit_loop(vk, ccmd, 1); // warmup
    double copy_ms = time_submit_loop(vk, ccmd, 5);
    double copy_gbs = (2.0 * (double)copy_bytes * copies) / (copy_ms * 1e6);
    std::printf("{\"lab\":\"memcpy-roofline\",\"copyMiB\":%llu,\"copies\":%d,"
                "\"copyMs\":%.4f,\"copyGBps\":%.2f,\"rtx4060SpecGBps\":272}\n",
                (unsigned long long)(copy_bytes >> 20), copies, copy_ms, copy_gbs);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &ccmd);
    destroy_buffer(vk, src);
    destroy_buffer(vk, dst);

    // ---- FP32 FMA throughput ----
    const uint32_t n = 4u * 1024u * 1024u; // 16 MiB
    const uint32_t iters = 256;
    const int dispatches = 10;
    Buf data = create_buffer(vk, (VkDeviceSize)n * 4,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::vector<float> init(n, 0.5f);
    upload(vk, data, init.data(), (VkDeviceSize)n * 4);
    Pipe p = create_pipeline(vk, argv[1], 1, sizeof(uint32_t) * 2 + sizeof(float) * 2);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet ds = make_descriptors(vk, p, {&data}, pool);
    struct { uint32_t n; uint32_t iters; float a; float b; } pc{n, iters, 0.9999f, 0.0001f};
    VkCommandBuffer fcmd = alloc_cmd(vk);
    begin_cmd(fcmd, false);
    vkCmdBindPipeline(fcmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(fcmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    for (int i = 0; i < dispatches; ++i) {
        vkCmdPushConstants(fcmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(fcmd, (n + 255u) / 256u, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(fcmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    vk_check(vkEndCommandBuffer(fcmd), "end fma");
    time_submit_loop(vk, fcmd, 1); // warmup
    double fma_ms = time_submit_loop(vk, fcmd, 3);
    double gflops = (2.0 * (double)n * iters * dispatches) / (fma_ms * 1e6);
    double ridge = gflops / copy_gbs;
    std::printf("{\"lab\":\"memcpy-roofline\",\"computeN\":%u,\"iters\":%u,"
                "\"dispatches\":%d,\"computeMs\":%.4f,\"gflops\":%.2f,"
                "\"ridgePointFlopPerByte\":%.1f}\n",
                n, iters, dispatches, fma_ms, gflops, ridge);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &fcmd);
    vkDestroyDescriptorPool(vk.device, pool, nullptr);
    destroy_pipeline(vk, p);
    destroy_buffer(vk, data);
    vk.shutdown();
    return 0;
}
