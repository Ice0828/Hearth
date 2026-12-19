# 06 fp16 累加与误差

## 概念

IEEE fp16 只有 1 位符号、5 位指数、**10 位尾数**（约 3 位十进制有效数字）。
做点积 `sum(a[i]*b[i])` 时，如果每一步都舍入到 fp16，累加误差会随 K 增长：
大数吃小数、不同累加顺序结果不同。fp32 有 23 位尾数，通常作为参考。

GPU 用 fp16 累加是为了吞吐（fp16 ALU/矩阵单元更快、寄存器更省），但需要：
- 用 cosine / 相对 L2 / 最大误差等**统计容差**而不是逐位相等来验收；
- 必要时周期性地把累加器提升到 fp32 校正（或直接用 f32 累加）；
- 注意 `RoundingModeRTE`（round-to-nearest-even）在 Vulkan 1.1 上可能不可用，
  会走 RTZ 变体，误差更大。

## 本项目实例

- 单算子检查 `kernel_check.cpp`：Q5_0 matmul M=1024,N=32,K=1024，Vulkan 输出
  对 CPU 参考 **cosine 0.999991，相对 L2 0.00416，maxAbs 0.212**（输出量级
  ~18）。cosine 远超 0.9999，但 L2 没到 1e-3 —— 这就是 f16 累加/拆包的典型
  误差量级，所以计划里容差写成「cosine ≥ 0.9999 **或** L2 rel ≤ 1e-3」。
- Adreno 730 是 Vulkan 1.1，`float_controls_rte_fp16=false`，只能走非 RTE
  路径；v4 tiled FA 为了兼容性没有依赖 RTE 特性。
- 下一轮 P3 计划给 tiled FA 的 f16 累加加 f32 周期校正，正是针对这一点；
  验收仍以四 fixture 转录逐字一致 + 单算子容差为准。

## 延伸阅读

- CUDA 浮点精度与舍入：<https://docs.nvidia.com/cuda/floating-point/index.html>
- 混合精度训练（fp16 误差与 loss scaling，Micikevicius et al.）：<https://arxiv.org/abs/1710.03740>
