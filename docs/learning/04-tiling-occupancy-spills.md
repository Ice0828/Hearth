# 04 tile、寄存器、占用率与 spill

## 概念

GPU 的每个线程有固定数量的寄存器，每个 workgroup 有固定大小的 shared memory
（LDS）。当 kernel 需要的数据放不进寄存器/shared 时：

- **tile（分块）**：把矩阵切成小块，先协作搬进 shared memory，再让每个线程
  从 shared 反复读，减少全局内存访问；代价是 shared 容量和同步。
- **占用率（occupancy）**：SM/CU 上同时驻留的 workgroup/线程越多，越能隐藏
  内存延迟；寄存器用得多会降低占用率。
- **spill（溢出）**：寄存器不够时编译器把变量存到栈/本地内存（实际在 L2/显存），
  延迟高、带宽大，性能骤降。反汇编/编译日志里的 `spills:fills` 就是它。

## 本项目实例

- r3 的 tiled FlashAttention 曾把 K/V tile-load 循环展开，编译器对动态索引的
  `f16vec4` shared store 产生大量寄存器 spill：v2 在 Mesa ANV 上 **215:353
  spills**、7330 条指令，v3 216:354 spills；结果不仅慢，还让 Intel UHD 挂死。
- 给两个 K/V 循环加 `[[dont_unroll]]` 后（v4）降到 **0:0 spills、1792 条指令**，
  compile 从 695 ms 降到 187.5 ms，RTX harness 上 encoder attention 从 19.97 ms
  降到 10.91 ms（1.83×）。这是「少展开反而更快」的经典例子。
- 另外 Adreno 730 warp size 是 64、RTX 是 32；shared memory 32 KB vs 48 KB，
  同一个 tile 参数在两边占用率不同，所以 tile 选择要兼顾设备。
- `lab/matmul-tile/` 用 naive vs shared-memory tiled matmul 直观演示分块收益。

## 延伸阅读

- CUDA C++ Programming Guide：寄存器/occupancy/shared memory：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#device-memory-accesses>
- Nsight Compute 寄存器压力与 spill 分析：<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#register-pressure>
