# 学习卡片索引（Whisper Vulkan 性能基础）

面向第一次接触 GPU 性能优化的 owner：每张卡约半页，先用直觉解释概念，再落到
Hearth Whisper Vulkan 的真实数字/代码位置，最后给 1–2 个延伸阅读链接。

| 卡片 | 一句话 | 对应项目实例 |
|---|---|---|
| [01 量化 block：Q5_0 / Q5_1](01-quantized-blocks.md) | 32 个权重打包成 22/24 字节，省 3× 显存但每次乘加前要拆包 | medium Q5_0 539 MB vs f16 ~1.5 GB；`mul_mm.comp` 拆包 |
| [02 Roofline 与算力/带宽上限](02-roofline.md) | 性能上限 = min(算力上限, 带宽上限)，看算术强度决定卡在哪边 | encoder matmul ~58 GFLOPS vs 理论 ~15 TFLOPS；decode matvec 带宽受限 |
| [03 Vulkan dispatch 与 barrier 开销](03-vulkan-dispatch-barriers.md) | 每次 dispatch/同步都有固定开销，小算子多了就被它吃掉 | decode 6.1 s / 38 步 × 1112 节点 ≈ 143 µs/节点 |
| [04 tile、寄存器、占用率与 spill](04-tiling-occupancy-spills.md) | 共享内存分块复用数据；寄存器不够就 spill 到慢内存 | r3 tiled FA v2 215:353 spills → v4 0 spills、1792 指令 |
| [05 FlashAttention 分块与 online softmax](05-flashattention-online-softmax.md) | 不写 N×N 矩阵，沿 K/V 分块滚动更新 max/sum/累加器 | encoder FA 12.0 s（34.6 s 的 35%）；tiled kernel v4 |
| [06 fp16 累加与误差](06-fp16-accumulation-error.md) | f16 只有 10 位尾数，长累加会漂；用 cosine/L2 容差量化影响 | Q5_0 单算子 cosine 0.99999 / L2 rel 0.42%；RTE 与 f32 校正 |

## 怎么读

1. 先读 02（全局框架），再看 01、04、05（Whisper 的三个主要瓶颈）。
2. 03 解释为什么 decode 慢得离谱；06 解释为什么 GPU 结果和 CPU 不是逐位相同。
3. 想亲手看到数字，去 `lab/` 跑四个玩具实验；想复现正式测量，看
   `scripts/whisper/bench/README.md` 与 `scripts/whisper/baselines/README.md`。
