# Lab 1：naive vs shared-memory tiled matmul

## 概念

计算 `C = A × B`（M=N=K=1024，f32）。每个输出元素要访问 K 个 A 元素和 K 个 B
元素。**naive** 内核每次乘加都直接从全局显存读 A/B，总读取量约 `M*N*2*K*4 B ≈ 8 GB`；
**tiled** 内核让一个 16×16 workgroup 协作把 A/B 的各 16×16 小块搬进 shared
memory 复用，全局读取量降约 16×，代价是两次 `barrier()` 和 shared 容量。

## 怎么跑

```bash
cd <repo> && ./lab/matmul-tile/run.sh
```

脚本用 `glslc --target-env=vulkan1.1` 编译两个 shader、`g++` 编译 `main.cpp`，
然后用 `flock /tmp/hearth-rtx.lock` + 停/启 `qwen4-strata`（trap 恢复）+
`VK_ICD_FILENAMES=nvidia_icd.json` + `timeout` 在 RTX 4060 上运行；**不会碰
Intel iGPU**。如果 Vulkan 头文件不在默认位置，设 `VK_HEADERS_DIR=...`。

## 看什么

每条 JSON 的 `ms`、`gflops`、`maxErr`/`rmsErr`。tiled 应比 naive 快，且数值
误差在 f32 舍入级别。`gflops` 用 `2*M*N*K/ms` 计算。

## 本次实测（RTX 4060 Laptop，2026-12-19）

| kernel | ms | GFLOPS | maxErr | rmsErr |
|---|---:|---:|---:|---:|
| naive | 2.5430 | 844.47 | 1.91e-05 | 2.44e-06 |
| tiled | 1.9224 | 1117.07 | 1.91e-05 | 2.44e-06 |

结论：共享内存分块把该形状提速 **1.32×**，数值与 naive 一致（误差来自 f32
累加顺序）。RTX 4060 的 L2 很大，naive 的重复读取有一部分被 L2 兜住，所以收益
没有「理论 16× 流量下降」那么夸张；在更大矩阵或移动端小缓存上分块收益更明显。
这也对应 `docs/learning/04-tiling-occupancy-spills.md`。
