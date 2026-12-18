# r5-opencl：OpenCL vs Vulkan 1.1 GEMM/FA 微基准 spike（item 93）

- 工作树：`/home/cww/orca/workspaces/Hearth/hearth-r5-opencl`
- 分支：`Ice0828/hearth-r5-opencl`（基于 `0168d9b`）
- 设备：`b01b1c26` Redmi K60（`23013RK75C` / `mondrian`，SM8475，Adreno 730，Android 15）
- 模型参考：`ggml-medium-q5_0.bin`（只用于核对形状；微基准不加载模型）
- 结论：**两个热内核均达到 ≥1.5× Vulkan 阈值（Q5_0 GEMM 同 shape 口径 3.15× / item 92 汇总口径 3.67×；tiled FA 2.56×）；按规则值得进入下一阶段移植评估，但不建议直接替换现有 Vulkan 后端。** 详见 §4 与文末实测对比表。

## 0. 预测（动手前填写，2026-12-19）

基线（item 92 第四轮 Vulkan 1.1，Adreno 730，medium Q5_0，编码器阶段）：
Q5_0 matmul 15.7 s ≈ 58 GFLOPS；tiled FA 12.0 s ≈ 18 GFLOPS。Vulkan 端到端
sample_16k batchMs 34.60 s / RTF 2.46。Adreno 730 FP32 峰值约 1.4–1.6 TFLOPS、f16 约 2×。

动手前预测（GFLOPS 口径 = 2·FLOPs / 内核时间）：

| 内核 | Vulkan 1.1 基线 | OpenCL 预测 | 预测相对 Vulkan | 理由 |
|---|---:|---:|---:|---|
| Q5_0 GEMM（encoder 形状） | ≈58 GFLOPS | **75 GFLOPS**（区间 60–95） | **≈1.3×**（区间 1.0–1.6×） | llama.cpp ggml-opencl 在 Adreno 750/830 上证明了 local-memory tiling + f32/f16 混合；但 730 是 A7x 老架构、驱动 0615.95，Q5_0 拆包指令多，Vulkan fixed-tile 已经把 per-op 效率做到约 4% FP32 峰值；OpenCL 未必能跨过 1.5×。 |
| tiled FA f16（1500×1500, D=64, h=16） | ≈18 GFLOPS | **30 GFLOPS**（区间 24–38） | **≈1.7×**（区间 1.3–2.1×） | Vulkan tiled FA 在 730 上只有 ~1.2% FP32 峰值，瓶颈在寄存器 spill/occupancy/同步；llama.cpp Adreno OpenCL `flash_attn_f16` 用单 subgroup(64)+local K/V tile+online softmax，理论上更适合 Adreno 的 wave64 调度，2-pass split-K 还能加占用率。 |
| 判定（热内核需 ≥1.5×） | — | 预测 **FA 达标、GEMM 临界/不达标** | — | 预计整体只能算「部分达标」；若 GEMM <1.5× 则 OpenCL 整条路线不划算（更重要也更重的热内核是 matmul）。最终以实测为准。 |

风险预设：Android 15 vendor namespace 可能阻止 shell 二进制 dlopen
`/vendor/lib64/libOpenCL.so`；Adreno OpenCL 编译器首 JIT 时间可能数秒；`cl_khr_fp16`
/`cl_qcom_*` 扩展与 730 实际支持以设备 dump 为准；绝不在主机 Intel iGPU 上跑 OpenCL
（本文所有 OpenCL 计算仅在手机 Adreno 730 上运行）。

---

## 1. 设备 OpenCL 能力 dump 与最小 kernel

### 1.1 能力 dump 与构建（完整输出）

`results/opencl_caps.txt`（`results/raw/probe-1.log` 的拷贝；probe 共跑 3 次，前 46 行能力 dump 与 build log 三次完全一致）：

```text
=== OpenCL probe (Adreno 730 only) ===
dlopen("libOpenCL.so") ... OK
clGetPlatformIDs: err=0 (CL_SUCCESS) nplat=1

--- Platform 0 ---
name:       QUALCOMM Snapdragon(TM)
vendor:     QUALCOMM
version:    OpenCL 3.0 QUALCOMM build: commit #c1fe339905 changeid #Id5fe42143e Date: 01/23/25 Thu Local Branch:  Remote Branch: refs/tags/AU_LINUX_ANDROID_LA.VENDOR.1.0.R1.11.00.00.816.269
profile:    FULL_PROFILE
extensions:  
clGetDeviceIDs: err=0 (CL_SUCCESS) ndev=1

=== Device 0 capability dump ===
CL_DEVICE_NAME:                    QUALCOMM Adreno(TM)
CL_DEVICE_VENDOR:                  QUALCOMM
CL_DEVICE_VERSION:                 OpenCL 3.0 Adreno(TM) 730
CL_DRIVER_VERSION:                 OpenCL 3.0 QUALCOMM build: commit #c1fe339905 changeid #Id5fe42143e Date: 01/23/25 Thu Local Branch:  Remote Branch: refs/tags/AU_LINUX_ANDROID_LA.VENDOR.1.0.R1.11.00.00.816.269 Compiler E031.38.11.14
CL_DEVICE_OPENCL_C_VERSION:        OpenCL C 3.0 Adreno(TM) 730
CL_DEVICE_PROFILE:                 FULL_PROFILE
CL_DEVICE_EXTENSIONS:
cl_khr_3d_image_writes cl_khr_byte_addressable_store cl_khr_depth_images cl_khr_egl_event cl_khr_egl_image cl_khr_fp16 cl_khr_gl_sharing cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics cl_khr_image2d_from_buffer cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_mipmap_image cl_khr_srgb_image_writes cl_khr_subgroups cl_qcom_accelerated_image_ops cl_qcom_android_ahardwarebuffer_host_ptr cl_qcom_android_native_buffer_host_ptr cl_qcom_bitreverse cl_qcom_compressed_image cl_qcom_create_buffer_from_image cl_qcom_dmabuf_host_ptr cl_qcom_dot_product8 cl_qcom_ext_host_ptr cl_qcom_ext_host_ptr_iocoherent cl_qcom_extended_query_image_info cl_qcom_extract_image_plane cl_qcom_filter_bicubic cl_qcom_ion_host_ptr cl_qcom_ml_ops cl_qcom_other_image cl_qcom_perf_hint cl_qcom_priority_hint cl_qcom_protected_context cl_qcom_recordable_queues cl_qcom_reqd_sub_group_size cl_qcom_subgroup_shuffle cl_qcom_vector_image_ops 
CL_DEVICE_TYPE:                    0x4 (GPU)
CL_DEVICE_MAX_COMPUTE_UNITS:       4
CL_DEVICE_MAX_CLOCK_FREQUENCY:     1 MHz
CL_DEVICE_ADDRESS_BITS:            64
CL_DEVICE_ENDIAN_LITTLE:           1
CL_DEVICE_AVAILABLE:               1
CL_DEVICE_COMPILER_AVAILABLE:      1
CL_DEVICE_IMAGE_SUPPORT:           1
CL_DEVICE_GLOBAL_MEM_SIZE:         5579.98 MB
CL_DEVICE_MAX_MEM_ALLOC_SIZE:      1024.00 MB
CL_DEVICE_LOCAL_MEM_SIZE:          32768 bytes (32.0 KB)
CL_DEVICE_LOCAL_MEM_TYPE:          CL_LOCAL
CL_DEVICE_MEM_BASE_ADDR_ALIGN:     1024 bits
CL_DEVICE_MAX_WORK_GROUP_SIZE:     1024
CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS:3
CL_DEVICE_MAX_WORK_ITEM_SIZES:     1024 1024 1024 
CL_DEVICE_HOST_UNIFIED_MEMORY:     1
CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT/HALF: 1 / 1
CL_DEVICE_SVM_CAPABILITIES:        ok 0xb
CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: 1
CL_DEVICE_MAX_NUM_SUB_GROUPS:      16
CL_DEVICE_SUB_GROUP_IFP:           1

=== SAXPY build ===
clBuildProgram: err=0 (CL_SUCCESS), compile_ms=30.114
--- build log (5 bytes) ---
Pass
--- end build log ---
kernel saxpy: max_wg=1024 preferred_wg_multiple=128
saxpy correctness: N=1048576 local=256 global=1048576 max_abs_err=4.768e-07
saxpy timing: iters=50 wall_total_ms=21.960 wall_per_launch_us=439.20 kernel_median_us=440.06 kernel_mean_us=425.79 min_us=336.90 max_us=454.91 effective_bw_GBps=28.6
saxpy repeats (median kernel us): 450.82 438.78 456.96

=== probe done ===
```

另两次 probe（`results/raw/probe-2.log`, `probe-3.log`）：

| probe run | clBuildProgram compile_ms | kernel_median_us | effective_bw_GBps | build log |
|---|---:|---:|---:|---|
| 1 | 30.114 | 440.06 | 28.6 | Pass |
| 2 | 28.716 | 432.90 | 29.1 | Pass |
| 3 | 29.675 | 430.08 | 29.3 | Pass |
| **中位 / 口径** | **29.7** | **432.90** | **29.1** | — |

- `dlopen("libOpenCL.so")` 在 adb shell 中成功（shell 的 `LD_LIBRARY_PATH` 为空）；
  `/vendor/etc/public.libraries.txt` 列有 `libOpenCL.so`。app 进程仍待单独验证（§4 风险）。
- 设备被识别为 `OpenCL 3.0 Adreno(TM) 730`，`FULL_PROFILE`；clamp 报
  `CL_DEVICE_MAX_CLOCK_FREQUENCY = 1 MHz` 明显是驱动占位值，未用于任何计算。
- 扩展齐全：`cl_khr_fp16`、`cl_khr_subgroups`、`cl_qcom_subgroup_shuffle`、
  `cl_qcom_dot_product8`、`cl_qcom_perf_hint`、`cl_qcom_priority_hint`、
  `cl_qcom_dmabuf_host_ptr`、`cl_qcom_android_ahardwarebuffer_host_ptr`、
  `cl_qcom_ml_ops` 等；`cl_khr_integer_dot_product` **不在**扩展列表中
  （llama.cpp 的整数点积路径需注意）。
- 编译器 build 字符串含 `E031.38.11.14`：不是 E17 quirks 分支；命中
  llama.cpp 的 E031<45 旧编译器分支（q6_K flat 规避），并且不满足 E031>=47
  的 vector subgroup broadcast 条件。
- SAXPY 最小 kernel：N=1 048 576，max_abs_err=4.768e-7（PASS），50 iters；
  三次 run 的 kernel median：440.06 / 432.90 / 430.08 µs → **432.9 µs**；
  有效带宽 **≈29.1 GB/s**（更早的空载 smoke run 曾见 363 µs ≈34.7 GB/s；
  正式 3 次报告取较保守的 29.1 GB/s）。该带宽仅作 roofline 参考，不参与阈值判定。
- 首次 JIT 时间：SAXPY ~30 ms；两个 benchmark kernel `clBuildProgram` 均为
  **80–110 ms**，build log 均为 5 字节 `Pass`，无 warning；远低于预测的“数秒”。

---

## 2. Q5_0 GEMM 微基准

### 2.1 形状与 FLOPs

采用 item 92 r3/r4 设备端 perf logger 日志里的 Whisper medium encoder 真实
q5_0 `MUL_MAT` 形状（每个 encoder 共 144 个 q5_0 GEMM）：

| 形状 | m | n | k | encoder 中次数 | 每次 FLOPs (2mnk) | encoder 合计 FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| A（attention q/k/v/out） | 1024 | 1500 | 1024 | 96 | 3.145 728 GFLOP | 301.990 GFLOP |
| B（FFN fc2） | 1024 | 1500 | 4096 | 24 | 12.582 912 GFLOP | 301.990 GFLOP |
| C（FFN fc1） | 4096 | 1500 | 1024 | 24 | 12.582 912 GFLOP | 301.990 GFLOP |
| **合计** | — | — | — | **144** | — | **905.970 GFLOP** |

### 2.2 数据布局、参考实现与精度

- **Q5_0 实际 block 布局修正**：任务文字写 “qh 8B”，但仓库 vendored ggml
  `ggml-common.h` L197–203 定义 `block_q5_0 { ggml_half d; uint8_t qh[4]; uint8_t qs[16]; }`
  → 2 + 4 + 16 = **22 B / 32 elements**（静态断言 22）。本实现按真实 22 B 布局
  直接读 packed block，不做 SoA 预处理。
- 权重生成：按 `ggml-quants.c` 的 `quantize_row_q5_0_ref`（L110）在主机用
  xorshift64* 确定性随机数生成 Q5_0 权重；激活 `src1` 为 f32 随机矩阵；
  CPU reference 按 `dequantize_row_q5_0`（L348）反量化后在主机用 OpenMP f32
  GEMM 计算。设备/主机共享 `src/common.h`，保证两边输入字节完全一致。
- 精度判据：cosine ≥ 0.9999 且 L2 relative error ≤ 1e-3（全部 PASS）：

| shape | n elements | cosine | L2 rel | max abs | nonfinite | 判定 |
|---|---:|---:|---:|---:|---:|---|
| A (1024×1500×1024) | 1 536 000 | 0.999999968 | 2.533e-4 | 3.523e-3 | 0 | PASS |
| B (1024×1500×4096) | 1 536 000 | 0.999999967 | 2.586e-4 | 1.762e-2 | 0 | PASS |
| C (4096×1500×1024) | 6 144 000 | 0.999999967 | 2.587e-4 | 1.665e-2 | 0 | PASS |

误差来源是 local A/B 以 half 存储（权重/激活各一次 f16 舍入）但累加保持
f32；L2 rel ≈2.5e-4 比 1e-3 门限低约 4×。

### 2.3 内核设计与变体调优

结构借鉴 llama.cpp `mul_mm_q5_0_f32_l4_lm.cl`：
`BK=32`（正好一个 Q5_0 block），每个 WG 负责 `(BM 输出行 × BN token)` 的 tile；
从 global 读 packed Q5_0 权重，拆 5-bit nibble、乘 fp16 `d` 后写入 local；
激活 f32 直接向量化载入 local；内层每线程计算 `TM×TN` 个输出，f32 累加。

在 shape A（1024×1500×1024）上实测 6 个代表变体（每次 `iters=3`，共 3 次独立
进程取中位；raw 日志 `results/raw/gemm-*-A-*.log`）：

| 变体 | BM×BN | TM×TN | WG | local A/B | local 读 | median ms | GFLOPS | 相对预期 |
|---|---|---|---:|---|---|---:|---:|---|
| v1 | 64×64 | 4×8 | 128 | float (16 KB) | 标量 | 440.396 | 7.14 | 上游 `local float` 路线的 730 实测（灾难） |
| v5 | 64×64 | 4×4 | 256 | half (8 KB) | 标量 | 37.674 | 83.50 | 接近动手前预测 75 GF |
| v8 | 64×64 | 4×4 | 256 | half (8 KB) | half4 向量 | 21.094 | 149.13 | 向量 local 读 1.8× |
| v11 | 64×128 | 4×8 | 256 | half (12 KB) | half4 向量 | 18.498 | 170.06 | 增大 BN 摊薄 A 拆包 |
| v14 | 128×64 | 4×8 | 256 | half (12 KB) | half4 向量 | 17.238 | 182.49 | 增大 BM 降低 B 流量 |
| **v15** | **128×128** | **4×8** | **512** | **half (16 KB)** | **half4 向量** | **15.034** | **209.24** | **最终选择；3.15× 同 shape Vulkan** |

关键发现（可迁移，见 §5）：

- `local float` 版本无论是否向量化都只有 ~4.7–7.1 GFLOPS（v1 440 ms；smoke 中
  `v4/v9` 约 4.7 GFLOPS），而换 `local half` 立刻到 57–83 GFLOPS，再加
  `half4` 向量读与 128×128 tile 到 **209–214 GFLOPS**，差 ~30×。
  llama.cpp 上游 `mul_mm_q5_0_f32_l4_lm.cl` 恰好用 `local float buf_a/buf_b`；
  在 730/E031.38 上不能假设上游内核会跑出 750/830 的性能。
- v15 在 shape A/B/C 的 3 次独立进程重复（每次 2 warmup + 5 timed）：
  kernel compile_ms 88–94 ms，max_wg=512，local=16 KB，spread 0.11–1.12%。

### 2.4 实测结果与 Vulkan 1.1 对比

Vulkan 基线取同一设备（`b01b1c26`）原始 perf logger 日志 `/tmp/r3-8-prof.err`
（r3 §8.4，0eb770e 插桩树，+2.6% 总开销）：

| shape | OpenCL v15 median ms（3 runs） | OpenCL GFLOPS | Vulkan per-op ms（r3 日志） | Vulkan GFLOPS | OpenCL 加速比 |
|---|---:|---:|---:|---:|---:|
| A 1024×1500×1024 | **15.034**（15.086 / 15.021 / 15.034） | **209.24** | 47.579 | 66.12 | **3.165×** |
| B 1024×1500×4096 | **58.898**（59.532 / 58.898 / 58.874） | **213.64** | 189.108 | 66.54 | **3.211×** |
| C 4096×1500×1024 | **59.221**（59.200 / 59.268 / 59.221） | **212.47** | 182.580 | 68.92 | **3.083×** |
| **encoder 144 ops 加权** | **4.278 s**（96·A + 24·B + 24·C） | **211.77** | **13.488 s** | **67.17** | **3.153×** |

- 对比 item 92 汇总口径 **15.7 s / ≈58 GFLOPS**：OpenCL 144 ops 4.278 s →
  3.67×（211.77 / 57.55 = 3.68×；按 58 计 3.65×）。注：15.7 s 含 cross graph 的
  48 次 shape A，而 58 GFLOPS 用 encoder 906 GFLOP 计算；上表用逐 shape 同口径
  给出更严格的 3.15×，两种口径都远超 1.5×。
- compile_ms 中位：A 93.6 / B 90.0 / C 88.1 ms；max_wg=512，local_mem=16 384 B。
- 原始日志：`results/raw/gemm-v15-{A,B,C}-{1,2,3}.log`；汇总
  `results/summary.json`；完整输出 dump 保存在主机
  `/home/cww/Downloads/opencl-spike/build/dumps/gemm-v15-{A,B,C}.bin`（不进仓库）。

---

## 3. tiled FlashAttention f16 微基准

### 3.1 形状、FLOPs 与参考

Whisper medium：`D=64`、`n_head=16`、encoder 序列 1500（非 causal、无 mask）；
decoder self-attn Q 448、cross-attn Q 448 / KV 1500。FLOPs 口径
`4 · H · Nq · Nkv · D`（QKᵀ + AV 两次 matmul，各 2·H·Nq·Nkv·D）。

| 形状 | Nq | Nkv | H | FLOPs | 说明 |
|---|---:|---:|---:|---:|---|
| self1500 | 1500 | 1500 | 16 | 9.216 GFLOP | 主目标：encoder 24 层 tiled FA |
| cross448 | 448 | 1500 | 16 | 2.752 512 GFLOP | decoder cross-attn shape |
| self448 | 448 | 448 | 16 | 822.084 MFLOP | decoder self-attn shape（微基准未做 causal mask，按全量算力测） |

Q/K/V 为 f16、O 为 f32，均在设备上由确定性随机数生成；CPU reference 在主机
f32 计算相同的 `softmax(scale·QKᵀ)V`（`scale=1/sqrt(64)`）。精度判据同 GEMM
（cosine ≥0.9999，L2 rel ≤1e-3）：

| 形状 | n elements | cosine | L2 rel | max abs | nonfinite | 判定 |
|---|---:|---:|---:|---:|---:|---|
| self1500 | 1 536 000 | 1.000000000 | 1.052e-6 | 9.499e-8 | 0 | PASS |
| cross448 | 458 752 | 1.000000000 | 1.054e-6 | 8.568e-8 | 0 | PASS |
| self448 | 458 752 | 1.000000000 | 5.806e-7 | 9.313e-8 | 0 | PASS |

### 3.2 内核设计与变体

基于 llama.cpp `flash_attn_f16.cl` 简化（单 KV head、无 mask/alibi/softcap/sinks、
无 causal）：WG=64（一个 Adreno wave），一个 work-item 负责一个 query 行
（`BLOCK_M=64`，每线程寄存 64 个 f32 Q 值 + 64 个 f32 O 累加），每轮把
`BLOCK_N×64` 的 K/V half4 tile 装入 local（local half4，8 KB @ BLOCK_N=32），
barrier 后做 4 个 key 一组的 dot、online softmax（`native_exp`，`FA_M_INIT=-3e38f`）
与 PV 累加；f16 输入、f32 累加。

- 变体：`BLOCK_N=32`（v1，local 8 KB，max_wg=896）vs `BLOCK_N=64`（v2，local 16 KB）：
  smoke 实测 self1500 v1 **45.4 GFLOPS** vs v2 **39.9 GFLOPS**（v2 慢 ~12%，
  本地 tile 翻倍降低占用率/抬高冲突）；最终选 **v1 BLOCK_N=32**。
- 布局说明：微基准用 head-major 连续的 `[H][S][D]` f16 布局，没有 ggml 的任意
  stride；真实 Hearth 张量需要按 stride 读取（FLOPs 不变，但带宽/对齐会不同），且
  Hearth Vulkan 是 f32 Q + f16 K/V，本实验按任务要求用 f16 Q/K/V，因此不包含
  Q 的 f32→f16 转换成本（§4 风险）。
- compile_ms 中位：self1500 82.8 ms、cross448 82.4 ms、self448 84.9 ms；
  max_wg=896，local_mem=8 192 B。

### 3.3 实测结果与 Vulkan 1.1 对比

3 次独立进程重复（每次 2 warmup + 5 timed）：

| 形状 | median ms（3 runs） | GFLOPS | spread | Vulkan 基线 | 对比 |
|---|---:|---:|---:|---|---|
| self1500 | **195.378**（195.378 / 201.206 / 194.987） | **47.17** | 3.18% | 500.102 ms/op，18.43 GFLOPS（r3 日志 24×500102 µs = 12.002 s） | **2.56×**（按 op 时间）/ 47.17/18.43=2.56× |
| cross448 | **61.260**（61.313 / 61.260 / 61.235） | **44.93** | 0.13% | 无单独逐 op 日志（按 18.43 GF 口径 ≈2.44×） | 约 2.4×（参考） |
| self448 | **18.521**（18.492 / 18.521 / 22.245*） | **44.39** | 20.3%* | 无单独逐 op 日志 | 约 2.4×（参考）；*一次 run 异常 22.2 ms，中位仍稳定 |

- encoder FA 24 层：Vulkan 12.002 s → OpenCL 4.689 s，**2.56×**。
- 原始日志：`results/raw/fa-{self1500,cross448,self448}-{1,2,3}.log`；
  三次 dump 验证日志 `results/validate-fa-*.log`；dump 主机路径
  `/home/cww/Downloads/opencl-spike/build/dumps/fa-*.bin`。
- 功耗/热状态：短时多次运行 spread 0.1–3%，无明显降频；self448 有一次 22.2 ms
  离群（中位不受影响），手机为共享设备，未见 hang/watchdog。

---

## 4. 对比、判定与移植风险

### 4.1 阈值判定

| 热内核 | OpenCL 实测 | Vulkan 1.1 基线 | 倍数 | ≥1.5× 阈值 |
|---|---:|---:|---:|---|
| Q5_0 GEMM（encoder 形状加权） | 211.77 GFLOPS（4.278 s / 144 ops） | 67.17 GFLOPS（13.488 s，逐 shape 同口径） | **3.15×**（按 item 92 15.7 s/58 GF 口径 3.65–3.67×） | **PASS** |
| tiled FA f16（self1500, D=64, h=16） | 47.17 GFLOPS（195.378 ms/op） | 18.43 GFLOPS（500.102 ms/op） | **2.56×**（按 18 GF 取整口径 2.62×） | **PASS** |

**判定：两个热内核都明显超过 1.5× 门槛。按任务预设规则，OpenCL 路线“值得考虑移植”**。
但这只是一个微基准判定，不等于“应立刻替换后端”；移植成本与未覆盖部分见下。

### 4.2 若只替换两个热内核的潜在收益（上限估算，非端到端预测）

| 项目 | Vulkan 1.1（设备日志） | OpenCL 微基准推算 | 节省 | 倍数 |
|---|---:|---:|---:|---:|
| encoder Q5_0 matmul（144 ops） | 13.488 s | 4.278 s | −9.210 s | 3.15× |
| encoder tiled FA（24 ops） | 12.002 s | 4.689 s | −7.314 s | 2.56× |
| **encoder 两项合计** | **25.490 s** | **8.967 s** | **−16.523 s** | **2.84×** |
| encoder 图总计（r3: 26.090 s） | 26.090 s | ≈9.57 s（其余算子不变假设） | −16.52 s | ≈2.73× |
| sample_16k batch（r4: 34.60 s / RTF 2.46） | 34.60 s | ≈18.08 s / RTF ≈1.29（假设 decoder/cross/调度全不变） | −16.52 s | ≈1.91× |

另有 cross graph 的 48 次 shape A q5_0 matmul（2.254 s → 0.722 s，约 −1.53 s）
可能受益，但本 spike 未测 cross graph 的完整算子/调度。以上箭头假设：kernel
效率能保持到真实张量布局、无额外显存拷贝、无额外调度开销、decoder 不回退；
真实移植收益会低于该上限。

### 4.3 移植工作量与风险

1. **架构/集成路径（最大不确定性）**：Hearth 的 Whisper 走 vendored whisper.cpp +
   打过 patch 的 ggml Vulkan backend；OpenCL 不是只换两个 kernel 即可。两个选项：
   - 把整个 Whisper GPU backend 切到 ggml-opencl（需要把 vendored ggml/whisper
     升级到含当前 `ggml-opencl` 的版本，r4-ggml 报告已评估与现有 Vulkan 1.1 patch
     冲突面大；还要重做 IM2COL、融合、tiled FA 等设备验证，并验证 whisper 全图
     算子覆盖/精度/文本输出）。不是 3–5 天可完成，建议作为独立 phase-2 项目（周级）。
   - Vulkan/OpenCL 混跑只把 matmul/FA 放 OpenCL：需要跨 API 共享张量（dmabuf/
     AHardwareBuffer host ptr 扩展存在但需自建互操作/同步/生命周期），或每 op
     h2d/d2h 拷贝；后者会把收益吃光。复杂度高、维护两条 GPU 路径，风险大。
2. **上游内核在 730 上不能直接复用**：本机实测 llama.cpp 风格 `local float`
   Q5_0 kernel 只有 7.1 GFLOPS，而 half-local + half4 + 128×128 达 209–214 GFLOPS
   （约 30×）。因此即使采用 ggml-opencl，也需要为 Adreno 730/E031.38 保留并维护
   本 spike 的 kernel 改写/调优（并处理其他 Q5_1/F16 matmul、matvec、conv、norm
   等算子；本 spike 只覆盖 Q5_0 GEMM 与 f16 FA）。
3. **未覆盖的解码器主路径**：r3/r4 中 decode 6.06 s / cross 2.30 s / conv 0.74 s
   不在本微基准内，尤其 decoder 每步 ~1112 节点、Q5_0 matvec 是主要成本。
   OpenCL 的 Q5_0 matvec、小 batch/多节点调度、kernel launch 开销、队列同步都未测；
   若 decoder 在 OpenCL 上变慢，端到端收益会显著缩水。必须先在同类 harness 上测
   Q5_0 matvec 与完整 decoder step。
4. **精度/文本回归**：GEMM（half local+f32 acc）L2 rel 2.5e-4、FA f16 输入 1e-6
   均过门限，但 r4-ggml 记录过 FA 对齐/尾部差异会改变标点；真实 Whisper 必须跑
   4 个 fixture 的文本/标点对比，且 Hearth Vulkan FA 实际是 f32 Q + f16 K/V，
   OpenCL 用 f16 Q 需确认额外转换开销与精度影响。
5. **驱动/设备差异**：设备是 A7x、编译器 E031.38.11.14；`q6_k_flat_old_compiler`
   （E031<45）等 workaround 分支会命中；E17 quirks 不适用；`cl_khr_integer_dot_product`
   缺失；`has_vector_subgroup_broadcast` 不满足（E031<47）。llama.cpp 官方
   verified 列表没有 730（只有 750/810/830/840/X1/X2），其他机型/驱动回归需自测。
6. **App 进程与发布**：adb shell（LD_LIBRARY_PATH 为空）dlopen `libOpenCL.so` 成功，
   且 vendor public.libraries 列出它；但 JNI/app linker namespace、不同 OEM ROM、
   Android 版本行为仍需一个最小 APK 验证。Qualcomm 预编译 kernel 库只面向
   840/850、X2，不覆盖 730，不能作为后备。首次 JIT 80–110 ms/kernel 很快，但全
   backend 数十个 kernel 需要磁盘二进制缓存（参考 llama.cpp program cache）。
7. **维护/平台成本**：OpenCL 路线主要利好 Qualcomm Android；Hearth 还支持
   Windows/macOS desktop（KMP）和非 Adreno Android，若保留 Vulkan 则长期维护
   两套 GPU 后端；若替换则桌面/其他 GPU 风险高。需要明确 per-device backend
   selection 与回退策略。
8. **热/稳定性**：本 spike 短跑稳定（spread 0.1–3%，一次 outlier），未做 30 分钟
   级持续压测与整图 watchdog 测试；Adreno 长时降频/驱动超时仍需验证。

### 4.4 建议

- **结论：达标，值得进入下一阶段（phase-2）立项评估；不是直接移植结论。**
- 建议的 phase-2（1–2 周，带 kill criteria）：
  1. 在同一 Adreno 730 上补测 OpenCL **Q5_0 matvec** 与 **完整 decoder step**
     （以及 cross graph），与 Vulkan 的 6.06 s / 2.30 s 对比；若 decoder 明显回退，
     只考虑 encoder 收益是否仍覆盖双后端成本。
  2. 用 llama.cpp ggml-opencl + 本 spike 改写内核跑**完整 Whisper encoder 图**
     （不只 2 个 kernel），验证调度开销、显存、IM2COL/conv、精度与 4 fixture 文本。
  3. 写最小 APK/JNI 验证 app 进程外 `libOpenCL.so` 加载与 kernel 缓存；评估
     Vulkan↔OpenCL 或全 backend 切换的工程量后再决定是否正式移植。
- 若 phase-2 通过：预期 encoder 26.1 s → ~9.6 s 量级、sample_16k batch ~34.6 s →
  ~18 s 量级（RTF 2.46 → ~1.3）；若 decoder 不能同步改善，仍值得用于长音频
  encoder-heavy 场景，但达不到 medium 实时。

---

## 5. 复盘卡

| 卡片项 | 内容 |
|---|---|
| **问题** | Adreno 730 上 Whisper medium Vulkan 1.1 的 encoder 由 Q5_0 matmul（13.5–15.7 s，约 58–67 GFLOPS）与 tiled FA（12.0 s，18.4 GFLOPS）主导；OpenCL/llama.cpp ggml-opencl 是否能在这两个热内核上达到 ≥1.5× Vulkan，从而值得考虑移植？ |
| **假设** | Adreno 的 wave64 + local-memory tiling + half/f32 混合在 OpenCL 上可能比当前 Vulkan 实现更高效；预测 GEMM ≈75 GFLOPS（1.3×，临界）、FA ≈30 GFLOPS（1.7×，达标）。 |
| **改动** | 写 dlopen 能力探测 + SAXPY（无主机 OpenCL）；实现原生 22 B Q5_0 packed GEMM（从 upstream `mul_mm_q5_0` 改写：half local + half4 向量读 + 可调 BM/BN，最终 128×128/4×8/WG512/f32 acc）与简化版 f16 tiled FA（upstream `flash_attn_f16`：WG64、BLOCK_N=32、local half4 K/V、online softmax、native_exp）；主机 CPU f32 reference 校验（cosine/L2）；全部 3 次独立进程重复取中位。 |
| **测量** | GEMM v15：A/B/C = 15.034/58.898/59.221 ms → 209.2/213.6/212.5 GFLOPS；encoder 144 ops 加权 211.77 GFLOPS（4.278 s vs Vulkan 同口径 13.488 s = **3.15×**；vs item 92 15.7 s/58 GF 口径 3.67×）；L2 rel 2.53–2.59e-4、cosine 0.99999997 PASS。FA：self1500 195.378 ms → **47.17 GFLOPS**（vs 500.102 ms/18.43 GF = **2.56×**）；cross448 44.93 GF、self448 44.39 GF；L2 rel ≤1.05e-6、cosine 1.0 PASS。 |
| **结论** | 两个热内核都超过 1.5× 门限（GEMM 3.15×、FA 2.56×），**值得推进移植评估**；但上游 Q5_0 的 `local float` 内核在 730/E031.38 上只有 7.1 GFLOPS（调优后 209+），说明必须设备定向调优，且 decoder matvec/整图集成/文本回归尚未验证，不能直接替换。 |
| **可迁移** | ① 同一 OpenCL 源码在 Adreno 上因 local 存储类型/向量化差可达 ~30×，绝不能把 750/830 或 upstream 的性能外推到 730，必须实测；② “共享输入生成 + CPU f32 reference + 3 次独立进程中位 + 超时清理”的微基准脚手架能挡住 7 GFLOPS 假阳性；③ 基线比较要用 device perf logger 的逐 shape 同口径，而不是 headline 汇总口径（两者可能差 ~15%）；④ half local + f32 acc 是精度/速度甜点；⑤ 判定达标后仍需 phase-2 覆盖 decoder/整图再谈移植。 |

---

## 6. 可复现命令

所有脚本都在 `docs/opencl-spike/scripts/`；设备端命令均遵循手机共享锁与超时约定
（`flock /tmp/hearth-phone.lock bash -c 'timeout <N> adb -s b01b1c26 ...'`），
且只在 `b01b1c26` Adreno 730 上跑 OpenCL；主机只做 NDK 交叉编译与 CPU reference。

```bash
# 0) 准备 Khronos OpenCL-Headers（仅头文件；NDK r27 交叉编译）
mkdir -p ~/Downloads/opencl-spike && cd ~/Downloads/opencl-spike
curl -sL https://github.com/KhronosGroup/OpenCL-Headers/archive/refs/heads/main.tar.gz \
  | tar xz && mv OpenCL-Headers-main OpenCL-Headers

# 1) 交叉编译 Android 二进制 + 主机 CPU reference（不运行主机 OpenCL）
cd /home/cww/orca/workspaces/Hearth/hearth-r5-opencl/docs/opencl-spike
bash scripts/build.sh
# 产物默认在 /home/cww/Downloads/opencl-spike/bin/{cl_probe,cl_bench,host_validate}
# 如需自定义路径：ANDROID_NDK_HOME=... OPENCL_HEADERS=... OUT_DIR=... BUILD_DIR=... bash scripts/build.sh

# 2) 一键设备运行（push → probe×3 → GEMM tuning/v15×3 → FA×3 → pull dump
#    → host_validate → aggregate summary.json → rm -rf 设备目录）
bash scripts/run-device.sh
# 该脚本内部每次 adb 都包在 flock /tmp/hearth-phone.lock + timeout 中，
# 默认使用 SERIAL=b01b1c26；KEEP_DEVICE=1 可跳过清理（调试）。

# 3) 单独手动跑一个 kernel（示意；务必保持 flock/timeout）
flock /tmp/hearth-phone.lock bash -c \
  'timeout 120 adb -s b01b1c26 shell "cd /data/local/tmp/hearth-r5-opencl && timeout 90 ./cl_bench gemm v15 1024 1500 1024 5"'
flock /tmp/hearth-phone.lock bash -c \
  'timeout 120 adb -s b01b1c26 shell "cd /data/local/tmp/hearth-r5-opencl && timeout 90 ./cl_bench fa v1 1500 1500 16 5"'

# 4) 用 dump 生成 CPU reference 校验（host，无需手机）
/home/cww/Downloads/opencl-spike/bin/host_validate gemm 1024 1500 1024 \
  /home/cww/Downloads/opencl-spike/build/dumps/gemm-v15-A.bin
/home/cww/Downloads/opencl-spike/bin/host_validate fa 1500 1500 16 \
  /home/cww/Downloads/opencl-spike/build/dumps/fa-self1500.bin

# 5) 清理（run-device.sh 已自动执行；手工确认）
flock /tmp/hearth-phone.lock bash -c \
  'timeout 30 adb -s b01b1c26 shell "rm -rf /data/local/tmp/hearth-r5-opencl"'
```

- 3 次重复取中位的逻辑在 `scripts/run-device.sh`：每个 shape/variant 启动 3 个
  独立 `cl_bench` 进程，每个进程 2 warmup + `iters` 次（GEMM v15/FA 为 5，tuning
  为 3）并用 `cl_event` profiling 取 kernel 中位；`scripts/aggregate.py` 对 3 次
  进程的 `median_ms`/`gflops` 取中位并写入 `results/summary.json`。
- 结果文件：`results/opencl_caps.txt`、`results/raw/*.log`、
  `results/validate-*.log`、`results/summary.json`；早期探索日志保留在
  `results/smoke/`。设备目录 `/data/local/tmp/hearth-r5-opencl` 最终已删除。
- 基线数据（只引用，不在本轮重跑 Vulkan）：`/tmp/r3-8-prof.err`、
  `/tmp/hearth-whisper-r3-fa-report.md` §8.4、`/tmp/hearth-whisper-r4-*.md`。

---

## 7. 参考来源

1. llama.cpp `ggml-opencl` 源码（MIT License，2026-12 快照，本地
   `/home/cww/Downloads/opencl-spike/ref/`）：
   - `docs/backend/OPENCL.md` — Adreno 支持范围/验证设备/编译器 quirks/缓存/Qualcomm
     预编译库说明。https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md
   - `ggml/src/ggml-opencl/ggml-opencl.cpp`（`get_adreno_gpu_gen`、E031/E17 quirks、
     Q5_0 dispatch）、`cl-common.cpp/h`、`fa_tune.h`。
   - `kernels/mul_mm_q5_0_f32_l4_lm.cl`、`kernels/gemm_noshuffle_q5_0_f32.cl`
     （本 spike GEMM 的结构来源）。
   - `kernels/flash_attn_f16.cl`（本 spike FA 的结构来源）。
2. llama.cpp PR：
   - #10693 “Introducing experimental OpenCL backend with support for Qualcomm Adreno GPUs”
     （2024-12，lhez）https://github.com/ggml-org/llama.cpp/pull/10693
   - #14987 “OpenCL: add initial FA support”（2025-08，rmatif）
     https://github.com/ggml-org/llama.cpp/pull/14987
   - #21313 / #23501（2026）OpenCL FA 优化（BLOCK_N=64/N_SPLIT/native exp/quantized KV，
     面向 X Elite/X2）。
3. Qualcomm Technologies：
   - “Introducing the new OpenCL GPU backend in llama.cpp for Qualcomm Adreno GPUs”
     （Qualcomm Developer Blog，2024-12 首发、2025-02 更新；转载：
     https://proandroiddev.com/introducing-the-new-opencl-gpu-backend-in-llama-cpp-for-qualcomm-adreno-gpus-4093655d334c）
   - Hongqiang Wang, “Introduction to the Qualcomm Adreno Optimized OpenCL backend for
     Llama.cpp”, IWOCL 2025.
     https://www.iwocl.org/wp-content/uploads/iwocl-2025-hongqiang-wang-lamacpp-backend-update.x70653.pdf
4. clpeak — `krrishnarraj/clpeak`，compute/memory bandwidth/latency 微基准思路参考。
   https://github.com/krrishnarraj/clpeak
5. Khronos OpenCL-Headers（仅头文件，交叉编译用）。
   https://github.com/KhronosGroup/OpenCL-Headers
6. 本仓库 vendored ggml（Q5_0 定义与量化参考）：
   `common-jni/src/main/cpp/whisper/upstream/ggml/src/ggml-common.h` L197–203，
   `ggml-quants.c` L110 `quantize_row_q5_0_ref`、L348 `dequantize_row_q5_0`。
7. 本分支前序报告/基线：
   - `/tmp/hearth-whisper-r3-fa-report.md`（r3 tiled FA 与设备端 §8.4 分项）；
   - `/tmp/r3-8-prof.err`（Adreno 730 原始 perf logger 日志，本轮对比基线）；
   - `/tmp/hearth-whisper-r4-fusion.md`、`/tmp/hearth-whisper-r4-ggml.md`、
     `/tmp/hearth-whisper-r4-conv.md`、`/tmp/hearth-whisper-r4-q51.md`；
   - 本工作树 `docs/opencl-spike/NOTES.md` 与 `results/summary.json`。

---

## 8. 实测对比总表（结论）

| 指标 | Vulkan 1.1 基线（Adreno 730，item 92） | OpenCL 3.0 实测（本 spike，中位） | 相对 Vulkan | 门槛 / 精度 | 结论 |
|---|---:|---:|---:|---|---|
| Q5_0 GEMM shape A 1024×1500×1024 | 47.579 ms/op，66.12 GFLOPS | **15.034 ms/op，209.24 GFLOPS** | **3.17×** | — | PASS |
| Q5_0 GEMM shape B 1024×1500×4096 | 189.108 ms/op，66.54 GFLOPS | **58.898 ms/op，213.64 GFLOPS** | **3.21×** | — | PASS |
| Q5_0 GEMM shape C 4096×1500×1024 | 182.580 ms/op，68.92 GFLOPS | **59.221 ms/op，212.47 GFLOPS** | **3.08×** | — | PASS |
| Q5_0 GEMM encoder 144 ops 加权 | 13.488 s，67.17 GFLOPS（headline 15.7 s/58 GF） | **4.278 s，211.77 GFLOPS** | **3.15×**（headline 口径 3.67×） | cos ≥0.9999 / L2 ≤1e-3：cos 0.99999997，L2 2.53–2.59e-4 | **PASS ≥1.5×** |
| tiled FA f16 self1500（D=64,H=16） | 500.102 ms/op，18.43 GFLOPS（24 ops=12.002 s） | **195.378 ms/op，47.17 GFLOPS**（24 ops=4.689 s） | **2.56×** | cos 1.0，L2 1.05e-6 | **PASS ≥1.5×** |
| tiled FA f16 cross448（448×1500,H=16） | 约 18.4 GFLOPS 口径（无逐 op 日志） | **61.260 ms/op，44.93 GFLOPS** | ≈2.44×（参考） | cos 1.0，L2 1.05e-6 | PASS（精度） |
| tiled FA f16 self448（448×448,H=16） | 约 18.4 GFLOPS 口径（无逐 op 日志） | **18.521 ms/op，44.39 GFLOPS** | ≈2.41×（参考） | cos 1.0，L2 5.81e-7 | PASS（精度） |
| 最小 kernel（SAXPY） | — | 432.9 µs，≈29.1 GB/s，max_abs_err 4.77e-7，JIT 29.7 ms | — | 精度 PASS | 设备可用 |
| 设备 OpenCL 能力 | — | OpenCL 3.0，Adreno 730，E031.38.11.14，4 CU，32 KB local，fp16/subgroups/qcom 扩展齐全；libOpenCL.so dlopen OK | — | — | — |
| **最终判定** | — | **两热内核均 ≥1.5× Vulkan（GEMM 3.15×、FA 2.56×）；预测的“GEMM 临界/不达标”被实测推翻** | — | — | **值得进入 phase-2 移植评估，不建议直接替换** |

*注：OpenCL 数值为 3 次独立进程重复的中位；Vulkan 为 r3 设备日志 `/tmp/r3-8-prof.err`
（0eb770e 插桩树，batchMs 35 954.5）的逐 shape 值。*
