# 上游 PR 拆分草稿（仅草稿，未 push、未开 PR）

> 说明：以下 4 个 PR 均基于 Hearth 仓库 pinned upstream（Whisper 1.8.2 / GGML 0.9.4）上的补丁拆分，**不是已提交到上游的 patch**。上游 main 的 `ggml-vulkan` 文件名/行号和内部结构（尤其是 `mul_mm.comp`/`vulkan-shaders-gen.cpp`、`flash_attn_tiled.comp`、graph compute 调度）可能已变化，owner 提交前需按下面「rebase 方法」在干净上游树重放并跑上游测试。全部补丁原始文件位于 `scripts/whisper/patches/`，Hearth 构建命令只用于复现证据；上游 PR 不应包含 Hearth 的 `HEARTH_VK_FORCE_VK11` 等调试钩子（除非上游愿意收）。

## 通用 rebase 方法

```bash
git clone https://github.com/ggml-org/llama.cpp.git upstream && cd upstream
# 若补丁针对 ggml-vulkan.cpp / shaders，优先从 Hearth 补丁提取对应 hunk：
patch -p1 --dry-run -i <hearth>/scripts/whisper/patches/<patch>.patch
# 处理上下文/接口差异：
#   - 上游若已有同功能（如 PR #30829/#34727 的 FA 调参、#13817/#17672/#13937 perf logger）
#     只保留差异部分；若上游结构变化太大，按「改动摘要」手工移植并保留测试证据。
# 每个 PR 单独分支、最小化 diff；不要带 Hearth 的固定 tile/vk11 gate/greedy 补丁。
```

建议拆分为 4 个 PR（按依赖/风险从低到高）。若时间有限，优先 PR 1（最小且独立）；PR 2–4 需要先与上游确认是否接受 Adreno 730/Vulkan 1.1 专用代码路径。

---

## PR 1：`vulkan: recreate timestamp query pool on Vulkan 1.1 in perf logger`

- **建议 base**：上游 main（llama.cpp `ggml/src/ggml-vulkan/ggml-vulkan.cpp`，`ggml_backend_vk_graph_compute` 的 `vk_perf_logger_enabled` 路径）。
- **Hearth 来源**：`scripts/whisper/patches/whisper-perf-logger.patch`（29 行）。
- **如何 rebase**：在 `ggml_backend_vk_graph_compute` 的 perf logger 分支中，把
  `if (ctx->device->num_queries < cgraph->n_nodes + 1)` 改为
  `if (ctx->device->num_queries < cgraph->n_nodes + 1 || ctx->device->properties.apiVersion < VK_API_VERSION_1_2)`，
  并在 `resetQueryPool(...)` 外包 `if (properties.apiVersion >= VK_API_VERSION_1_2)`。上游如已改用 `VK_EXT_host_query_reset` 或 `vkCmdResetQueryPool`，可只保留版本判断并适配。
- **改动摘要**：Vulkan 1.1 设备上 `vkResetQueryPool` 动态入口为空，`GGML_VK_PERF_LOGGER=1` 在首个图 SIGSEGV（Adreno 730，fault addr 0x0，栈顶 `vk::Device::resetQueryPool`）。在 `apiVersion < 1.2` 时 destroy/create query pool（创建隐式重置所有 query），1.2+ 保持原路径；不改变计时记账逻辑。
- **测试证据**：
  - Host RTX 4060，`HEARTH_VK_FORCE_VK11=1 GGML_VK_PERF_LOGGER=1`，`bench_host` rc=0，34 个 `Vulkan Timings` 块，文本正确（jfk_trim）。
  - Host 原生 Vulkan 1.3/1.4 perf logger rc=0，行为不变。
  - 真机 Adreno 730（Vulkan 1.1.128），`GGML_VK_PERF_LOGGER=1` rc=0，`jfk_trim` 34 个 timing 块，文本 exact；非 perf 路径四 fixture 无回归。
- **风险**：极低。仅在 perf logger 开启时改变 1.1 路径；每图重建 query pool 有少量分配开销（仅诊断开关）。若上游要求支持 `VK_EXT_host_query_reset`，可用扩展特性替代重建。

---

## PR 2：`vulkan: faster tiled flash attention for Adreno 730 (Vulkan 1.1)`

- **建议 base**：上游 main 的 `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_tiled.comp`、`vulkan-shaders-gen.cpp`、`ggml-vulkan.cpp`（tiled FA 支持判定与 dispatch 参数；需对照上游 `get_fa_tuning_params_scalar` / `flash_attn.comp` 现状，可能合并/改写而非替换）。
- **Hearth 来源**：`scripts/whisper/patches/whisper-vulkan-vk11-spike-shaders.patch` 中的 `flash_attn_tiled.comp` 重写（339 行 diff）及 `scripts/whisper/patches/whisper-vulkan-vk11-spike.patch` 中 ~18 行的 supported 对齐/步长保护。
- **如何 rebase**：
  1. 上游若已用 scalar/generic FA 覆盖 Adreno，先比较调参；本改动核心是「WG=4×64 行组、256 线程、2 KB Q shared、K/V 直接 global 读、无 tile 内 barrier、D_split 8/4、subgroupShuffleXor 归约、在线 softmax 列组合并、`gl_SubgroupSize` 跨 subgroup shared fallback」。
  2. 若上游 shader 布局改版，保留相同映射与 `D=64/80/128`、f16 K/V、f32 累加语义；host 侧保留 q/k/v 步长与 mask `nb[1] == KV*2` 保护。
  3. `TILE_BC` 对 d64 设为 32（d80/d128 保持 32）；对 NVIDIA subgroup 32 走 shared 2.5 KB fallback。
- **改动摘要**：v4 每个 64 线程 WG 用 ~23.4 KB shared、1 wave/SP、tile 内十余个 barrier；v5b 把 shared 降到 2 KB（NVIDIA fallback 2.5 KB）、WG 提到 256 线程（4×64 行组）、去掉 K/V/p/red shared staging 与 tile 内 barrier，按行组/列组用 subgroup shuffle 做 QK 部分点积和 online softmax 合并。supported 判定增加 f16vec4 对齐/mask 连续性约束，不满足时回退既有 generic 路径。
- **测试证据**：
  - CPU reference：5 种形状（D=64/80/128，含 mask/batch=2/非连续步长），maxErr ≤ 6.7e-7，L2 rel ≤ 8.9e-7，cosine 1.00000000；`spirv-val` 通过，无 NaN。
  - Adreno 730 dispatch 微基准（N=1500 KV=1536 H=16 D=64）：507.7 → 111.0 ms（4.57×）；encoder 24 层 12.0 → 2.66 s。Decoder 形状 3–5× 加速。
  - RTX 4060：FA 12.02 → 6.07 ms（1.98×）；forced-vk11 端到端四 fixture 3 轮中位 batch −21.6% ~ −34.5%，文本逐字节一致。
  - 真机四 fixture 文本/分段/时间戳与基线完全一致，sample_16k batch 34.7 → 22.8 s（仅本线时）。
- **风险**：中等。改动是移动 GPU 定向调优（Adreno warp 64/32 KB shared）；需确保 NVIDIA/AMD 走 fallback 且不回归；shader 假定 K/V 可按 f16vec4 行索引（前置对齐守卫已避免误用）；上游若已有类似 scalar FA 调参，应二选一保留而不叠加两套 tiled 路径。

---

## PR 3：`vulkan: pre-dequantize Q5_0/Q5_1 weights to fixed-tile f16 matmul on Vulkan 1.1`

- **建议 base**：上游 main 的 `ggml-vulkan.cpp`、`vulkan-shaders/mul_mm.comp`、`vulkan-shaders-gen.cpp`（需要上游已有固定 tile Q5_0/Q5_1 路径；若上游没有 Hearth 的 fixed-tile 宏，则本 PR 需先拆出 fixed-tile 前置 PR 或改用上游 `mul_mm` 生成器接口）。
- **Hearth 来源**：`scripts/whisper/patches/whisper-f16-weights.patch`（105 行）。注意：该补丁依赖 Hearth 的先置补丁 `whisper-vulkan-fixed-tile.patch`（Q5_0/Q5_1 固定 64×64 路径、`MULMAT_FIXED_TILES` 宏、`pipeline_...fixed_m`）。
- **如何 rebase**：
  1. 上游 main 若没有 `MULMAT_FIXED_TILES`，需要把固定 tile 模板与 Q5_0/Q5_1 fixed 生成一并作为前置 PR；本 PR 只保留：`mul_mm.comp` fixed 路径 `DATA_A_F16` 的 `.xy` 适配 + `vulkan-shaders-gen.cpp` 生成 `matmul_f16_f32_f16acc_fixed_m` + `ggml-vulkan.cpp` 专用 `pipeline_f16_f32_fixed_m`、`ggml_vk_mul_mat_q_f16` 的 pre-dequant 触发条件与 `HEARTH_VK_PREDEQUANT=0` 开关。
  2. 触发条件保留 `apiVersion < VK_API_VERSION_1_2`、非 coopmat/2、fp16、Q5_0/Q5_1、`ne11≥64`、`ne01/ne10` 64 对齐、2D batch=1、连续 F32 B。若上游有 `ggml_vk_dim01_contiguous` 差异需适配。
  3. 删除 Hearth 特有命名/env 前缀（可改为通用 opt-out 或按上游约定）；不要把 predequant 默认打开到所有设备。
- **改动摘要**：复用既有 `qx_needs_dequant` → `prealloc_x`（f16）路径，每个权重矩阵先 dequant 一次（O(1) 拆包），再用固定 64×64/64 线程 f16×f32→f16acc kernel 计算；`prealloc_x` 峰值 8 MiB（medium 最大权重 4096×1024×2 B）。不改其他 quant/F16 pipeline，不新增常驻缓存。
- **测试证据**：
  - 真机 L1（ggml backend matmul CPU 参考）：Q5_0 三形状 −29.3% ~ −31.5%，Q5_1 三形状 −31.3% ~ −31.5%；`nan=0`，cos ≥0.9999，relL2 前后逐位一致（f16acc 固有 ~6e-3）。
  - 真机 L2（medium Q5_0，单独本线）：sample_16k 34.75 → 29.12 s（−16.2%），四 fixture 文本 exact，sample 置信度逐位一致；VRAM 增量 ~8 MiB。
  - 回归：Q4_0/Q8_0/F16 默认 vs 关闭差异在 ±1.6% 噪声内，输出数值一致；host/android 干净重建通过；RTX 强制 vk11 模拟数值逐位一致（耗时中性/略慢 2–4%），桌面 coopmat2 不触发。
- **风险**：中高。收益强依赖目标 GPU（Adreno 730 vk11）与固定 tile 内核；上游维护者可能不接受仅 vk11 的专门路径，或要求与 generic f16 kernel 统一；f16 累加影响精度只在容差内（cos/L2 门），需要明确 `HEARTH_VK_PREDEQUANT` opt-out 与文档；8 MiB scratch 虽小但每次 matmul 前多一次 dequant dispatch（已含在计时内）。

---

## PR 4：`vulkan: batch small graph submits and fuse decode matvec epilogues on Vulkan 1.1`

- **建议 base**：上游 main 的 `ggml/src/ggml-vulkan/ggml-vulkan.cpp`、`vulkan-shaders/mul_mat_vec_iface.glsl`、`vulkan-shaders/mul_mat_vec_base.glsl`（graph compute 提交循环与 matvec fusion flags）。
- **Hearth 来源**：`scripts/whisper/patches/whisper-decode-dispatch.patch`（419 行）。注意：该补丁依赖 Hearth 的 vk11 逐节点提交回退与 `HEARTH_VK_FORCE_VK11`；上游若没有该 vk11 逻辑，本 PR 只需「小图批处理 + epilogue 融合」部分。
- **如何 rebase**：
  1. **小图分类**：新增 `hearth_vk_small_ops_graph()`（仅 `apiVersion < 1.2` 生效；图中存在 `FLASH_ATTN_EXT` 且 `src0->ne[1]>8`、`MUL_MAT` 行数 >8、或其它算子元素数 >262144 时判非小图）。小图 `nodes_per_submit=128`，并把逐节点 submit 条件改为 `hearth_vk11 && !small_ops`；小图跳过 `ggml_vk_graph_optimize` 节点重排。上游若已有 `nodes_per_submit`/`GGML_VK_NODES_PER_SUBMIT`，可改为按图特征设置该值，而不是另起分支。
  2. **epilogue 融合**：仅小图、1 token（`ggml_nrows(mul)==1`）、f32 输出、无重叠时，融合 `MUL_MAT+ADD+SCALE` 与 `MUL_MAT+ADD+GELU`；在 `vk_mat_vec_push_constants` 末尾加 `float scalar`、`MAT_VEC_FUSION_FLAGS_SCALAR/GELU`，在 `apply_fusion_epilogue()` 写回前执行（与独立 SCALE/GELU 公式一致）；保留 `VIEW+CPY` 分支的 f32 守卫（Hearth medium f16 KV 下不触发）。
  3. 可移除 `HEARTH_VK_STATS` 诊断或改为上游风格日志；确保 `kMaxPendingSamples`/采样器/KV cache 语义不变；不新增 buffer。
- **改动摘要**：vk11 小图（Whisper decoder 1112 节点、824 非空）恢复图纸批提交（128 节点/submit），submit 次数 438→4/图；非空 dispatch 824→390（Q SCALE、FFN GELU 融入 matvec）。encoder/cross 等大图继续逐节点提交避免 KGSL watchdog。无新 buffer。
- **测试证据**：
  - Host RTX 4060 forced-vk11（3 轮中位）：sample_16k batchMs 917.2→800.5 ms（−12.7%）；稳态 decoder GPU 图 11.564→9.523 ms（−17.65%）；四 fixture 文本一致，confidence 差 ≤4.35e-6（FMA 重排），分段不变。
  - Host 原生（Vulkan 1.2+）不触发小图分支，文本一致，性能噪声内。
  - 真机 Adreno 730（单独本线 5 轮）：submit 438→4/图，非空节点 824→390，`HEARTH_VK_STATS` 验证；四 fixture 文本/置信度逐位一致；sample 中位 34.66→33.44 s（−3.5%）；单独本线 decode GPU 图 4.738→3.868 s（−18.4%），与 FA 重写叠加后 decode 图约 2.6 s。
- **风险**：中高。图上批提交在移动 GPU 上有 watchdog/驱动稳定性权衡，必须保留「大图逐节点」门禁；epilogue 融合改变浮点结合顺序（NVIDIA 上 ~1e-6 confidence 漂移，文本不变；greedy temp-0 可复现）；批量提交后 Adreno `writeTimestamp` per-op 归因可能失真，只应引用图总时间/端到端计时；上游可能倾向采用其 runtime epicode 生成框架（如 #33412）而非静态 flags，可讨论合并方式。

---

## 不建议直接上游化的部分

- Hearth 特有调试钩子/环境变量：`HEARTH_VK_FORCE_VK11`、`HEARTH_VK_STATS`、`HEARTH_VK_PREDEQUANT`（可作为本仓库测试开关保留；上游可换成通用 env 或不带）。
- `whisper-greedy-sampling.patch`、`whisper-vulkan-fixed-tile.patch` 的 Q5_0/Q5_1 固定 tile 主体（若上游没有对应路径，需作为前置 PR 单独评审）。
- `scripts/whisper/bench/**` 与 Hearth 专属基线/学习材料/lab（属于 Hearth 资产，不作为 ggml 上游 PR；可作为独立工具仓库/文档展示）。
- OpenCL/NPU spike 代码与报告（`docs/opencl-spike/**`、`docs/npu-spike/**`）未进入 runtime，不构成上游 PR。
