# Lab 3：Q5_0 拆包流式读取 vs 预解量化 f16

## 概念

Q5_0 每 32 个权重打包成 22 字节（fp16 `d` 2B + `qh` 4B + `qs` 16B），而
预解量化成 f16 要 64 字节/32 权重。这个实验读同一组权重（4096×1024，值域
-16..15、`d=1`，完全可精确表示）并做相同的求和：

- `gemv_q5_0.comp`：每线程解码一个 Q5_0 block（位提取 + 还原 5-bit 有符号数 +
  乘 `d` + 加）；
- `gemv_f16.comp`：每线程读同一 block 的 16 个 uint（32 个 fp16）直接拆半加。

两者计算量接近（Q5_0 多了位运算和整数转浮点），但 Q5_0 权重字节数只有
f16 的 1/2.67（为了 32-bit 对齐，实验里每个 block 从 22B 补到 24B；真实
ggml 包是 22B，比例约 2.91×）。结果同时输出各自 GPU 求和值，应一致。

## 怎么跑

```bash
cd <repo> && ./lab/dequant-vs-f16/run.sh
```

脚本自带 RTX 协议（flock、qwen4-strata stop/start+trap、NVIDIA ICD、timeout），
编译两个 shader 和 `main.cpp`；不碰 Intel iGPU。

## 看什么

`q5Ms`、`f16Ms`、`speedup`、`readGBps`、`sumRelDiff`。Q5_0 用更少字节，在
带宽受限场景应更快；如果算力/拆包指令成为瓶颈，则可能不划算。

## 本次实测（RTX 4060 Laptop，2026-12-19）

| kernel | weightBytes | ms | readGB/s | sum |
|---|---:|---:|---:|---:|
| q5_0_stream | 3,145,728（24B/block，含对齐填充） | 0.00826 | 381.01 | -2097152 |
| f16_stream | 8,388,608 | 0.02435 | 344.43 | -2097152 |

`sumRelDiff = 0`，Q5_0 流式读取+拆包比 f16 快 **2.95×**（字节比 2.67× 加上更少
的读请求）。注：本实验工作集 3–8 MB 大部分能驻留 RTX 4060 的 L2，因此
readGBps 高于 DRAM 带宽（见 `lab/memcpy-roofline` 的 225 GB/s）；它证明的是
**数据体积/指令开销方向**。真实 medium 权重 539 MB 远超 L2，会落在 DRAM 带宽
区间；同时 decode n=1 时是带宽受限，所以省字节直接有收益（对应
`docs/learning/01-quantized-blocks.md`、`02-roofline.md`）。
