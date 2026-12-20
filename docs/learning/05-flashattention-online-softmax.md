# 05 FlashAttention 分块与 online softmax

## 概念

标准 attention 要算 `S = QKᵀ`（形状 N×KV），再 softmax 得到 N×KV 概率矩阵，
最后乘 V。序列长时 N×KV 矩阵很大，反复读写显存成为瓶颈。

FlashAttention 把 K/V 沿序列方向切成 tile，对每个 tile 算局部 `QKᵀ`，
用 **online softmax** 滚动更新每一行的运行最大值 `m`、归一化分母 `l` 和
输出累加器 `O`：

```
新 m = max(旧 m, tile 行最大值)
缩放因子 = exp(旧 m - 新 m)
O = O * 缩放因子 + exp(S_tile - 新 m) @ V_tile
l = l * 缩放因子 + sum(exp(S_tile - 新 m))
```

最后 `O /= l`。全程不落盘 N×KV 矩阵，只保留 O（N×D）和每行标量状态；
代价是重算和更复杂的同步/掩码，以及 f16 累加误差（见 06）。

## 本项目实例

- Whisper medium encoder attention 形状：N=1500，KV=1536，D=64，16 头。
  Adreno 730 上 tiled FA 共 **12.0 s**，占 batch 34.6 s 的约 35%，是第二大瓶颈；
  decode 38 步里每步也有 48 个 FA 节点。
- r3 的 v4 tiled kernel 用共享内存 tile + 行归约（不用 subgroup 假设，兼容
  Adreno 64-wide warp），在 RTX 上 encoder shape 10.9 ms，数值对 CPU 参考
  maxErr ≤ 1.8e-7（v1 是 20.0 ms；v3 的 subgroup 版本数值错误被丢弃）。
- 当前 `ggml-vulkan` 在 Vulkan 1.1 上默认走 tiled FA（见
  `whisper-vulkan-vk11-spike.patch` 的 `ggml_vk_flash_attn_tiled_try`），
  perf logger 输出里的 `FLASH_ATTN_EXT: 24 x 508723 us` 就是它。

## 延伸阅读

- FlashAttention 论文（Dao et al., 2022）：<https://arxiv.org/abs/2205.14135>
- llama.cpp Vulkan flash attention shader：<https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp>
