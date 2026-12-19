# r5-opencl 预研笔记（社区工作、驱动/编译器线索、借用点）

日期：2026-12-19 · 设备：`b01b1c26`（Redmi K60 / `23013RK75C` / `mondrian`，Adreno 730，
Android 15，OpenCL 3.0，编译器 **E031.38.11.14**）

## 1. 社区工作：llama.cpp `ggml-opencl`

来源：llama.cpp 仓库 `ggml/src/ggml-opencl/`（2026-12 快照，下载到
`/home/cww/Downloads/opencl-spike/ref/`）。

- 入口/说明：`docs/backend/OPENCL.md`。
  - 后端最初面向 **Qualcomm Adreno**；Android/Windows ARM64 验证设备列表为
    Adreno 750 / 810 / 830 / 840 / X1-85 / X2-90（**没有 730**）。
  - 文档称：带新驱动/编译器的 A6x 可用，但手机 A6x 通常因驱动/编译器过旧不支持。
  - 代码 `get_adreno_gpu_gen()` 明确把 `"730"`, `"740"`, `"750"` 归为 **A7X**；
    即 730 在架构分支上被当作 A7X 支持，但未进入官方 verified 列表。
  - 需要 `cl_khr_fp16`、`cl_khr_subgroups` 等；Adreno 上 wave size 固定 64。
  - 提供磁盘 kernel 二进制缓存（`GGML_OPENCL_KERNEL_CACHE_DIR`）。
  - 提供 Qualcomm 预编译 kernel 动态库下载（仅 840/850、X2；本实验未使用）。
- Adreno 编译器 workaround：
  - `adreno_e17_compiler_quirks()` 针对 **E17** 编译器（Adreno 8xx/DX 新驱动）；
    本机是 **E031.38.11.14**，不是 E17，E17 quirks 不适用。
  - `q6_k_flat_old_compiler`：E031 且 < 45 时启用 q6_K flat mul_mat 规避；
    注释明确 E031.38（Adreno 642L）、E031.41（Adreno 740）会错编译，E031.45 修复。
    本机 E031.38.11.14 命中该旧编译器分支（本实验只测 Q5_0，不涉及 q6_K）。
  - `has_vector_subgroup_broadcast` 需要 E031 >= 47；本机 38 不满足，因此上游依赖
    `cl_qcom_subgroup_shuffle` 的 N_SPLIT>1 FA 路径不能直接假定可用。
  - A7X 上 vocab-size 的 Q4_K/Q5_K/Q6_K lm_head 默认回退 CPU（`GGML_OPENCL_A7X_LMHEAD_CPU=1`）。
- Q5_0 GEMM 内核：`mul_mm_q5_0_f32_l4_lm.cl`（l4 = 128×64? 实际 `BM=64 BN=64 BK=32
  TM=4 TN=8`，128 线程）与 `gemm_noshuffle_q5_0_f32.cl`。
  - 上游 `mul_mm_q5_0_f32_l4_lm.cl` 使用 **`local float buf_a/buf_b`** 和 SoA 权重视图
    (`src0_qs/qh/d` 分离)。
  - 本次实测：同一 `local float` 路线在 730/E031.38 上只有 **7.1 GFLOPS**；
    改成 **half local + half4 向量读 + 更大 BM/BN** 后达到 **209–214 GFLOPS**
    （约 30×）。因此上游内核不能直接当作 730 上的性能预期，必须按设备改写/调优。
- FlashAttention：`flash_attn_f16.cl` / `flash_attn_f32_f16.cl` / `fa_tune.h`。
  - A7X/A8X 上使用 `BLOCK_M = 64`（= wave64 单 subgroup）、local half K/V tile、
    online softmax、`native_exp`、`FA_M_INIT=-3e38f`（上游注释：部分老 Adreno 上
    无穷操作数导致 exp 误编译，故用大负数代替 -inf）。
  - 上游还包含 causal/mask/alibi/softcap/GQA/N_SPLIT 等分支；本 spike 只保留
    Whisper encoder/cross 所需的非 causal、无 mask、GQA=1、D=64 主循环。
  - 我们在 730 上测了 `BLOCK_N=32` vs `64`：`32` 更快（local 8 KB vs 16 KB，
    占用率优先）；最终 `BLOCK_N=32` 约 45–47 GFLOPS。
- 社区 PR / 资料：
  - llama.cpp #10693（2024-12）初始 OpenCL Adreno 后端（lhez 等）。
  - llama.cpp #14987（2025-08）OpenCL 初始 FlashAttention 支持。
  - llama.cpp #21313 / #23501（2026）OpenCL FA 优化（BLOCK_N=64、N_SPLIT、native exp），
    主要目标 Snapdragon X Elite/X2（WoA），不是手机 730。
  - Qualcomm 2024-12/2025-02 博客：llama.cpp OpenCL backend for Adreno GPUs
    （与 PR #10693 对应）；IWOCL 2025 演讲 *Introduction to the Qualcomm AdrenoTM
    Optimized OpenCL backend for Llama.cpp*。
- clpeak（`krrishnarraj/clpeak`）：思路参考——先测设备能力/时钟/带宽/峰值作为
  roofline 对照；本 spike 用 SAXPY 测有效带宽（~29 GB/s），未在主机 GPU 上运行 OpenCL。

## 2. 本仓库已有 Vulkan 1.1 基线（item 92，r3/r4）

- 设备端原始 perf logger 日志：`/tmp/r3-8-prof.err`（2026-12-18，0eb770e 插桩树，
  sample_16k，batchMs 35 954.5）：
  - `FLASH_ATTN_EXT: 24 x 500102 us`（encoder FA 12.002 s，18.43 GFLOPS）。
  - `MUL_MAT q5_0` encoder 144 次：
    - `m=1024 n=1500 k=1024`: 96 × 47 579 us（66.08 GFLOPS）
    - `m=1024 n=1500 k=4096`: 24 × 189 108 us（66.53 GFLOPS）
    - `m=4096 n=1500 k=1024`: 24 × 182 580 us（68.88 GFLOPS）
    - encoder matmul 合计 13.488 s（905.97 GFLOP → 67.17 GFLOPS）。
  - item 92 报告 quoted 的“Q5_0 matmul 15.7 s ≈ 58 GFLOPS”把 cross graph 的
    48 次 shape A（2.254 s）计入分子、而 FLOPs 只算 encoder（905.97 GFLOP），
    所以是保守的混合口径；逐 shape 与同口径比较见 REPORT。
  - encoder 总计 26.090 s：conv 0.742 + encoder 26.090 + cross 2.300 = 29.132 s；
    sample_16k batchMs 34.60 s / RTF 2.46（r4 引用）。
- r3 tiled FA shader 实际是 **f32 Q / f16 K/V**、WG=64、TILE_BC=64、BR=8，
  shared 为 f16 K/V；本 spike FA 用 f16 Q/K/V（任务要求 f16），因此省了
  Q 的 f32 f16 转换与一半 Q 读带宽，报告里作为风险保留。
- r4-ggml 报告指出：把 vendored whisper.cpp 的 ggml 升到 master 以拿新 ggml-opencl
  冲突面很大，且 Adreno 上 FA 对齐/尾部数值会改变标点；移植不能只看微基准。

## 3. 设备与工具链事实

- 设备 `b01b1c26`：`ro.product.device=mondrian`，`ro.product.model=23013RK75C`，
  kernel `5.10.236-android12-9-...`，aarch64。
- `/vendor/lib64/libOpenCL.so`（163 264 B）、`/vendor/etc/public.libraries.txt`
  包含 `libOpenCL.so`。
- adb shell 的 `LD_LIBRARY_PATH` 为空，`dlopen("libOpenCL.so")` 仍成功
  （说明在该 ROM 的 shell linker namespace 中可直接找到；app 进程仍需单独验证）。
- 本机 OpenCL compiler 版本字符串：`... Compiler E031.38.11.14`。
- clBuildProgram 实测：SAXPY 约 29–30 ms；GEMM/FA 内核约 80–110 ms，build log `Pass`。
- 主机只用于交叉编译（NDK r27）与 CPU f32 reference（OpenMP），从未在主机
  Intel iGPU/任何主机 GPU 上运行 OpenCL/Vulkan 计算。

## 4. 我们借用/改写的具体内容与许可

- Q5_0 kernel：结构/加载映射/分块思路来自 llama.cpp
  `ggml/src/ggml-opencl/kernels/mul_mm_q5_0_f32_l4_lm.cl`（llama.cpp MIT License）；
  改写为直接读原生 ggml 22 B packed block（去掉 SoA 预处理）、half local、
  half4 向量 local 读、BM/BN 可调、f32 累加、边界处理。
- FA kernel：来自 llama.cpp `ggml/src/ggml-opencl/kernels/flash_attn_f16.cl`
  （MIT License）；保留 wave64 一行一 query、local half4 K/V tile、online softmax、
  native_exp 思路；删去 mask/alibi/softcap/sinks/GQA 分支。
- Q5_0 量化/反量化算法：按 vendored ggml
  `common-jni/src/main/cpp/whisper/upstream/ggml/src/ggml-quants.c`
  `quantize_row_q5_0_ref`（L110）、`dequantize_row_q5_0`（L348）在主机重实现，
  用于生成/校验测试字节；block 布局见 `ggml-common.h` L197-203。
- 基线 shaping/性能数字：r3 报告 `/tmp/hearth-whisper-r3-fa-report.md` §8.4 与
  `/tmp/r3-8-prof.err`；r4 融合/ggml 报告 `/tmp/hearth-whisper-r4-*.md`。
