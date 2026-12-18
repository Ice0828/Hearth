# 01 量化 block：Q5_0 / Q5_1 布局与拆包

## 概念

模型权重通常不需要 fp32 精度。量化把一小段连续的权重（一个 block）用更少的
bit 表示：存一个缩放系数，再存每个权重的低位整数。

ggml 的 **Q5_0** 每 32 个权重一个 block，共 **22 字节**（5.5 bit/权重）：

| 字段 | 大小 | 含义 |
|---|---:|---|
| `d` | 2 B (fp16) | block 缩放系数 |
| `qh` | 4 B | 32 个权重的第 5 位（最高位），1 bit/权重 |
| `qs` | 16 B | 32 个权重的低 4 位，4 bit/权重 |

反量化公式：`w[i] = d * ((int5_i) )`，其中 `int5 = (低4位 | (高位<<4)) - 16`。
**Q5_1** 多一个 fp16 偏置 `m`（24 字节 / 32 权重，6 bit/权重）：
`w[i] = d * int5_i + m`，非对称量化，精度略高、带宽多 9%。

拆包（unpack）是纯位运算 + 乘加：每个元素要从 `qs`/`qh` 取位、符号扩展、乘
`d`（Q5_1 再加 `m`），再把结果喂给点积。它省了显存带宽，却把成本转到 ALU/指令上。

## 本项目实例

- Whisper medium Q5_0 模型文件 539 MB；如果换 f16 约 1.5 GB，显存/带宽都要 3×。
- 设备端 Adreno 730 上，encoder 的 Q5_0 `MUL_MAT` 共约 15.7 s，是 batch 34.6 s
  的第一大项；`ggml-vulkan` 的 `mul_mm.comp`（及 fixed-tile 版本）在 shader 内
  每次从 Q5_0 block 拆包再乘加。`whisper-vulkan-vk11-spike-shaders.patch` 里
  的 `mul_mm_funcs.glsl` 就是 Q5_0/Q5_1 的拆包实现。
- 第二轮计划里的 P2「预解量化 f16 权重」就是想省掉重复拆包，但 f16 权重占
  3× 显存，medium 需要按层 scratch；这体现了「带宽 vs 算力」的权衡（见 02）。
- 单算子微基准 `scripts/whisper/bench/host/kernel_check.cpp` 用 Q5_0 权重
  (M=1024,N=32,K=1024) 与 CPU 参考对比，cosine 0.999991，说明拆包逻辑正确。

## 延伸阅读

- ggml 量化实现（Q5_0/Q5_1 block 结构）：<https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c>
- llama.cpp 量化文档/类型说明：<https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md>
