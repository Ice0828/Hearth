# 02 Roofline 与算力/带宽上限

## 概念

Roofline 模型用一句话估计性能上限：

```
可达性能 <= min(峰值算力, 算术强度 × 峰值带宽)
算术强度 = 总浮点运算量 FLOPs / 总搬运字节数 Bytes
```

- 算术强度低 → **带宽受限（memory-bound）**：GPU 大部分时间在等数据。
- 算术强度高 → **算力受限（compute-bound）**：GPU 在等 ALU/矩阵单元。
- 两条线的交点叫 **ridge point**（本机约 15 TFLOPS / 272 GB/s ≈ 55 FLOP/B）。

因此优化方向完全不同：带宽受限要减少字节（量化、复用、融合），算力受限要
减少 FLOPs 或提高吞吐（更好的指令/tile/精度）。

## 本项目实例（RTX 4060 Laptop 量级）

- 理论峰值：FP32 ~15 TFLOPS（~3072 核 × 2 × ~2.4 GHz），显存带宽 ~272 GB/s；
  实测可跑出的 copy 带宽见 `lab/memcpy-roofline/`。
- **encoder matmul**（m=1024,n=1500,k=1024）：权重 Q5_0 ~1.06 MB，FLOPs ≈
  2×1024×1500×1024 ≈ 3.1 GFLOP，算术强度 ~3000 FLOP/B → 典型 compute-bound。
  Adreno 730 上 Q5_0 matmul 阶段 ~15.7 s，实际约 58 GFLOPS（离 GPU 峰值很远，
  因为量化拆包、f16 累加、移动端占用率等）。
- **decode matvec**（n=1）：同样的权重只乘一个向量，FLOPs 2×m×k，强度掉到
  ~2 FLOP/B → 带宽受限；Adreno 上 38 步 × 1112 节点 decode 共 6.1 s，很大
  一部分是反复读权重 + 小 kernel dispatch 开销（见 03）。
- **Q5_0 vs f16**：f16 权重字节是 Q5_0 的 ~3×，decode 带宽受限时预解量化反而
  可能更慢；encoder compute-bound 时才可能因省指令获益（P2 的决策依据）。

## 延伸阅读

- Roofline 模型概览：<https://en.wikipedia.org/wiki/Roofline_model>
- NVIDIA Nsight Compute roofline 分析：<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline>
