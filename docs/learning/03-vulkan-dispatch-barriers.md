# 03 Vulkan dispatch 与 barrier 开销

## 概念

在 Vulkan compute 里，一次「算子」通常要：

1. 绑定 pipeline / descriptor set / push constants；
2. 记录 `vkCmdDispatch` 到 command buffer；
3. 如果前后有数据依赖，插入 `vkCmdPipelineBarrier`（等待前序写入可见）；
4. 把 command buffer 提交到 queue，必要时等 fence。

每一步都有固定成本：CPU 侧记录/提交、驱动校验、GPU 前端取指令、barrier 的
cache flush / 等所有 workgroup 完成。**当单个 kernel 只有几微秒时，这些固定
开销会主导总时间**。GPU 通常靠把多个 dispatch 录进同一 command buffer、减少
不必要的 barrier、合并小算子来摊薄开销。

## 本项目实例

- Adreno 730 decode：38 步 × 1112 节点 ≈ 42,000 次 dispatch，共 6.1 s，折合
  **≈143 µs/节点**。而单看一个 ADD 节点在 perf logger 里只有几 µs（见
  `GGML_VK_PERF_LOGGER=1` 输出），说明每节点时间大部分是 submit/同步/小算子
  固定开销，而不是浮点计算。
- `ggml-vulkan` 在 Vulkan 1.1 路径（Adreno）上因为缺少某些能力/保守策略，会
  更频繁地按节点 submit；r4 的融合补丁把 decoder 的 46.8% 节点消掉，就是
  直接减少 dispatch 次数。
- 用 `scripts/whisper/bench/device.sh --perf-logger` 可以在真机上看到每个图的
  `Total time` 和每个 op 的 `N x avg us`，这就是定位 dispatch 开销的探针。
- 玩具实验 `lab/dispatch-overhead/` 在 RTX 4060 上测 N 次空 dispatch 的时间，
  直接看到 µs/次 的固定成本。

## 延伸阅读

- Vulkan 同步与 barrier 示例（Khronos wiki）：<https://github.com/KhronosGroup/Vulkan-Docs/wiki/Synchronization-Examples>
- Khronos Vulkan 规范：queries/pipelines/barriers：<https://docs.vulkan.org/spec/latest/chapters/synchronization.html>
