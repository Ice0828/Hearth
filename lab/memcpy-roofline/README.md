# Lab 4：显存 copy 带宽 + FP32 FMA 吞吐 → roofline

## 概念

Roofline 用两个硬件上限夹住性能：

- 带宽上限：`bytes/time`（GB/s）。本实验用 device-local buffer 的
  `vkCmdCopyBuffer` 测大块搬运（读写都算，GB/s = 2×copyBytes/time）。
- 算力上限：`FLOPs/time`（GFLOPS）。本实验用单元素 256 次独立 FMA 的 shader
  测 FP32 吞吐（每次 FMA 计 2 FLOP）。

两者交点 = `ridge point = GFLOPS / GB/s`（FLOP/Byte）：算术强度高于它是
compute-bound，低于它是 memory-bound。

## 怎么跑

```bash
cd <repo> && ./lab/memcpy-roofline/run.sh
```

脚本自带 RTX 协议（flock、qwen4-strata stop/start+trap、NVIDIA ICD、timeout），
不碰 Intel iGPU。需要 ~512 MB 空闲显存（两个 256 MiB buffer）。

## 看什么

`copyGBps`、`gflops`、`ridgePointFlopPerByte`；对照 RTX 4060 Laptop 规格
（约 272 GB/s 显存带宽、FP32 峰值约 15 TFLOPS）。

## 本次实测（RTX 4060 Laptop，2026-12-19）

| 指标 | 实测 | 规格/备注 |
|---|---:|---|
| 256 MiB copy ×10 | 23.79 ms | — |
| copy 带宽 | **225.69 GB/s** | 约 272 GB/s 的 83% |
| FP32 FMA | **7574.35 GFLOPS** | 约 15 TFLOPS 的 ~50% |
| ridge point | **33.6 FLOP/Byte** | 7574 / 225.7 |

结论：这个实测 roofline 的交点约 **34 FLOP/B**。Whisper encoder 的
`MUL_MAT`（m=1024,n=1500,k=1024，算术强度 >1000 FLOP/B）在 compute-bound 区；
decode 的 n=1 matvec（约 2 FLOP/B）在 bandwidth-bound 区。因此「预解量化权重」
省指令但把字节翻 ~3× 对 decode 可能反而变慢，对 encoder 才可能有利（对应
`docs/learning/02-roofline.md`）。
