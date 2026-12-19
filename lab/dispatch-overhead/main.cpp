// Lab 2: cost of many small dispatches vs one/large work on RTX compute queue.
#include "vk_min.hpp"
#include <chrono>

static double submit_loop(VkApp& vk, VkCommandBuffer cmd, int submits) {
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
    if (argc < 2) { std::fprintf(stderr, "usage: dispatch_lab noop.spv\n"); return 2; }
    VkApp vk;
    vk.init();
    Pipe p = create_pipeline(vk, argv[1], 1, 0);
    Buf out = create_buffer(vk, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet ds = make_descriptors(vk, p, {&out}, pool);

    // Empty command buffer submit+wait baseline.
    VkCommandBuffer empty = alloc_cmd(vk);
    begin_cmd(empty, false);
    vk_check(vkEndCommandBuffer(empty), "end empty");
    double empty_ms = submit_loop(vk, empty, 100);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &empty);
    std::printf("{\"lab\":\"dispatch-overhead\",\"emptySubmitMs\":%.5f}\n", empty_ms);

    const uint32_t counts[] = {1, 16, 128, 1024, 4096};
    for (uint32_t n : counts) {
        VkCommandBuffer cmd = alloc_cmd(vk);
        begin_cmd(cmd, false);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        for (uint32_t i = 0; i < n; ++i) vkCmdDispatch(cmd, 1, 1, 1);
        vk_check(vkEndCommandBuffer(cmd), "end");
        int submits = n <= 128 ? 20 : 5;
        // warmup one submit
        submit_loop(vk, cmd, 1);
        double ms = submit_loop(vk, cmd, submits);
        double us_total = ms * 1000.0;
        std::printf("{\"lab\":\"dispatch-overhead\",\"dispatches\":%u,\"submits\":%d,"
                    "\"msPerSubmit\":%.5f,\"totalUs\":%.2f,\"usPerDispatch\":%.4f}\n",
                    n, submits, ms, us_total, us_total / n);
        vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &cmd);
    }
    vkDestroyDescriptorPool(vk.device, pool, nullptr);
    destroy_buffer(vk, out);
    destroy_pipeline(vk, p);
    vk.shutdown();
    return 0;
}
