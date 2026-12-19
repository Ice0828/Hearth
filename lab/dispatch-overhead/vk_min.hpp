// Minimal Vulkan 1.x compute helper for the Hearth learning labs.
// Self-contained C++17 + Vulkan C API; no Hearth runtime dependencies.
#pragma once
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static inline void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "Vulkan error %d at %s\n", (int)r, what);
        std::exit(2);
    }
}

struct VkApp {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    uint32_t queue_family = 0;

    void init() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "hearth-learning-lab";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

        uint32_t n = 0;
        vk_check(vkEnumeratePhysicalDevices(instance, &n, nullptr), "enumerate");
        if (n == 0) throw std::runtime_error("no Vulkan physical device");
        std::vector<VkPhysicalDevice> devs(n);
        vk_check(vkEnumeratePhysicalDevices(instance, &n, devs.data()), "enumerate2");
        phys = devs[0];
        vkGetPhysicalDeviceProperties(phys, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) {
            throw std::runtime_error("need Vulkan >= 1.1");
        }

        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qs.data());
        bool found = false;
        for (uint32_t i = 0; i < qn; ++i) {
            if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qs[i].queueCount > 0) {
                queue_family = i;
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("no compute queue");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        vk_check(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = queue_family;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk_check(vkCreateCommandPool(device, &pci, nullptr, &cmd_pool), "vkCreateCommandPool");

        std::printf("{\"device\":\"%s\",\"apiVersion\":\"%u.%u.%u\",\"timestampPeriodNs\":%.3f}\n",
                    props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
                    VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
                    props.limits.timestampPeriod);
    }

    void shutdown() {
        if (device) vkDeviceWaitIdle(device);
        if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

static inline uint32_t find_mem_type(VkApp& vk, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(vk.phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    throw std::runtime_error("no suitable memory type");
}

struct Buf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

static inline Buf create_buffer(VkApp& vk, VkDeviceSize size, VkBufferUsageFlags usage,
                                VkMemoryPropertyFlags memprops) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(vk.device, &bci, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vk.device, b.buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_mem_type(vk, req.memoryTypeBits, memprops);
    vk_check(vkAllocateMemory(vk.device, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(vk.device, b.buffer, b.mem, 0), "vkBindBufferMemory");
    if (memprops & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vk_check(vkMapMemory(vk.device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
    }
    return b;
}

static inline void destroy_buffer(VkApp& vk, Buf& b) {
    if (b.mapped) vkUnmapMemory(vk.device, b.mem);
    if (b.buffer) vkDestroyBuffer(vk.device, b.buffer, nullptr);
    if (b.mem) vkFreeMemory(vk.device, b.mem, nullptr);
    b = Buf{};
}

static inline VkCommandBuffer alloc_cmd(VkApp& vk) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = vk.cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(vk.device, &ai, &cmd), "allocate cmd");
    return cmd;
}

static inline void begin_cmd(VkCommandBuffer cmd, bool once = true) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = once ? VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT : 0;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "begin cmd");
}

static inline void submit_wait(VkApp& vk, VkCommandBuffer cmd) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(vk.queue), "vkQueueWaitIdle");
}

static inline void run_once(VkApp& vk, VkCommandBuffer cmd) {
    vk_check(vkEndCommandBuffer(cmd), "end cmd");
    submit_wait(vk, cmd);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1, &cmd);
}

static inline void upload(VkApp& vk, Buf& dst, const void* data, VkDeviceSize size) {
    Buf staging = create_buffer(vk, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(staging.mapped, data, (size_t)size);
    VkCommandBuffer cmd = alloc_cmd(vk);
    begin_cmd(cmd);
    VkBufferCopy c{0, 0, size};
    vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &c);
    run_once(vk, cmd);
    destroy_buffer(vk, staging);
}

static inline void download(VkApp& vk, Buf& src, void* data, VkDeviceSize size) {
    Buf staging = create_buffer(vk, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkCommandBuffer cmd = alloc_cmd(vk);
    begin_cmd(cmd);
    VkBufferCopy c{0, 0, size};
    vkCmdCopyBuffer(cmd, src.buffer, staging.buffer, 1, &c);
    run_once(vk, cmd);
    std::memcpy(data, staging.mapped, (size_t)size);
    destroy_buffer(vk, staging);
}

struct Pipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t nbindings = 0;
};

static inline std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open SPIR-V: " + path);
    size_t n = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> w((n + 3) / 4);
    f.read(reinterpret_cast<char*>(w.data()), (std::streamsize)n);
    return w;
}

static inline Pipe create_pipeline(VkApp& vk, const std::string& spv, uint32_t nbindings,
                                   uint32_t push_size = 0) {
    Pipe p;
    p.nbindings = nbindings;
    auto code = read_spv(spv);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(vk.device, &smci, nullptr, &mod), "shader module");

    std::vector<VkDescriptorSetLayoutBinding> bindings(nbindings);
    for (uint32_t i = 0; i < nbindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = nbindings;
    dslci.pBindings = bindings.data();
    vk_check(vkCreateDescriptorSetLayout(vk.device, &dslci, nullptr, &p.dsl), "dsl");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = push_size;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.dsl;
    if (push_size) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    vk_check(vkCreatePipelineLayout(vk.device, &plci, nullptr, &p.layout), "pipeline layout");

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = p.layout;
    vk_check(vkCreateComputePipelines(vk.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline),
             "create compute pipeline");
    vkDestroyShaderModule(vk.device, mod, nullptr);
    return p;
}

static inline void destroy_pipeline(VkApp& vk, Pipe& p) {
    if (p.pipeline) vkDestroyPipeline(vk.device, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(vk.device, p.layout, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(vk.device, p.dsl, nullptr);
    p = Pipe{};
}

static inline VkDescriptorSet make_descriptors(VkApp& vk, Pipe& p,
                                               const std::vector<Buf*>& bufs,
                                               VkDescriptorPool& pool) {
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &sz;
    vk_check(vkCreateDescriptorPool(vk.device, &dpci, nullptr, &pool), "descriptor pool");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(vk.device, &ai, &set), "alloc ds");
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        infos[i].buffer = bufs[i]->buffer;
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk.device, (uint32_t)bufs.size(), writes.data(), 0, nullptr);
    return set;
}
