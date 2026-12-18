# lab：四个可亲手跑的 Vulkan 玩具实验

四个独立小目录都不依赖 Hearth runtime 的构建产物；每个目录自带 shader、
C++ driver、`run.sh`（编译 + 运行）和中文 README。所有 `run.sh` **内置 RTX
协议**：`flock /tmp/hearth-rtx.lock` → `systemctl --user stop qwen4-strata`
并 `trap` 退出时重启 → `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`
→ `timeout`；脚本结束后检查并保证 `qwen4-strata` 为 active，绝不在 Intel
iGPU 上运行。

| 目录 | 实验 | 本次实测要点（RTX 4060 Laptop） |
|---|---|---|
| `matmul-tile/` | naive vs 16×16 shared-memory tiled f32 matmul | naive 2.543 ms / 844 GFLOPS → tiled 1.922 ms / 1117 GFLOPS（1.32×），误差 1.9e-5 |
| `dispatch-overhead/` | N 个 trivial dispatch 的固定成本 | submit+wait ~24 µs；边际 ~0.14 µs/dispatch（128→4096 斜率） |
| `dequant-vs-f16/` | Q5_0 流式拆包 vs 预解量化 f16 读取求和 | Q5_0 8.26 µs vs f16 24.35 µs → 2.95×，sum 完全一致 |
| `memcpy-roofline/` | 256 MiB copy 带宽 + FP32 FMA 吞吐 | copy 225.7 GB/s（~83% spec），FMA 7574 GFLOPS，ridge 33.6 FLOP/B |

依赖：`glslc`、`g++`、Vulkan loader（`-lvulkan`）和 Vulkan-Headers；本机头
文件位于 `build/translation-runtime/Vulkan-Headers/include`，脚本会自动查找，
也可用 `VK_HEADERS_DIR` 指定。各目录按需删除生成的 `.spv`/二进制后再提交。
