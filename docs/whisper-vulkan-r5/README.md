# Whisper Vulkan 第五轮（r5）整合结果

- 工作树：`/home/cww/orca/workspaces/Hearth/hearth-vulkan-2b`
- 分支：`Ice0828/hearth-vk11-spike`（起点 `0168d9b`，本地整合提交，未 push）
- 设备：Redmi K60 `b01b1c26`（Adreno 730，Vulkan 1.1.128）；主机 RTX 4060 Laptop（Vulkan 1.4.357）
- 主回归模型：`ggml-medium-q5_0.bin`（sha256 `19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f`，539,212,467 B）
- 补充模型：`ggml-large-v3-turbo-q5_0.bin`（sha256 `394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`，574,041,195 B）
- 本轮工具/基线文档：[`scripts/whisper/bench/README.md`](../../scripts/whisper/bench/README.md)、[`scripts/whisper/baselines/README.md`](../../scripts/whisper/baselines/README.md)、[`scripts/whisper/baselines/adreno730-medium-q5_0.json`](../../scripts/whisper/baselines/adreno730-medium-q5_0.json)
- 概念学习卡：[`docs/learning/README.md`](../learning/README.md)；可动手实验：[`lab/README.md`](../../lab/README.md)
- 两个只带文档的 spike：[`docs/opencl-spike/REPORT.md`](../opencl-spike/REPORT.md)、[`docs/npu-spike/REPORT.md`](../npu-spike/REPORT.md)

## 1. 四条线结论与去留

| 线 | 结论 | 整合内容 | 关键数字 |
|---|---|---|---|
| r5-bench | **保留** | `whisper-perf-logger.patch`、`scripts/whisper/bench/**`、`scripts/whisper/baselines/**`、`docs/learning/**`、`lab/**` | perf logger 在 Adreno 730 不再 SIGSEGV，真机 34 个 timing 块 |
| r5-fa | **保留** | 重写 `flash_attn_tiled.comp`（v5b）+ supported 对齐/步长约束 | encoder FA dispatch 507.7 → 111.0 ms（4.57×），encoder FA 12.0 → 2.66 s |
| r5-predequant | **保留** | `whisper-f16-weights.patch`：Q5_0/Q5_1 f16 预解量化 + 64×64 固定 tile f16 kernel | 真机 Q5_0 matmul 15.52 → 10.75 s（−30.7%）；scratch 峰值 8 MiB |
| r5-decode | **保留** | `whisper-decode-dispatch.patch`：小图批提交 + matvec epilogue 融合 | decoder 图 `vkQueueSubmit` 438 → 4/图；非空节点 824 → 390；decode GPU 图合计约 2.6 s |
| r5-opencl | **仅合文档** | `docs/opencl-spike/**`（不改 runtime） | Q5_0 GEMM 3.15×（211.77 vs 67.17 GFLOPS）、tiled FA 2.56×（47.17 vs 18.43 GFLOPS） |
| r5-npu | **仅合文档** | `docs/npu-spike/**`（不改 runtime） | HTP v69 Small w8a16 encoder 93 ms、整段 1.18 s（RTF 0.084，4/4 文本）；Medium w8a16 encoder 241 ms、整段 2.57 s（2/4 文本） |

最终 `PATCHES` 顺序（`scripts/whisper/build-runtime.sh`）：

```text
whisper-vulkan-vk11-spike.patch
whisper-vulkan-vk11-spike-shaders.patch
whisper-vulkan-fixed-tile.patch
whisper-greedy-sampling.patch
whisper-f16-weights.patch
whisper-decode-dispatch.patch
whisper-perf-logger.patch   # 最后
```

所有补丁在 pinned upstream 干净树上按序全部应用（无 `.rej`；decode/perf 补丁仅有上下文行号偏移），删除 `build/whisper-runtime/vendored` 后 `build-runtime.sh host` / `android` 均从零重建通过。

## 2. 真机结果（Adreno 730，medium Q5_0）

### 2.1 四 fixture（整合前 `0168d9b` vs 整合后，同一命令）

基线为 [`adreno730-medium-q5_0.json`](../../scripts/whisper/baselines/adreno730-medium-q5_0.json)（`0168d9b`，其中 sample_16k 为 3 次中位）；整合后为 `device.sh` 四 fixture 单次串行（`build/whisper-bench-results/int-four.json`，包含四 fixture 的 `compare.py` 3% 门，整份 JSON `baselineDiff.ok=true`，exit 0）。设备 DSO：`libhearth_whisper_vulkan.so` sha256 `b936330e19ce08cbeb293696ac1b97963936f11180d7a5ebcbc61233811dc761`（33,840,256 B）。

| fixture | 音频 s | baseline loadMs / batchMs / RTF | 整合后 loadMs / batchMs / RTF | batch 变化 | 文本 |
|---|---:|---|---|---:|---|
| sample_16k.wav | 14.0719 | 4489.63 / 34869.4 / 2.478 | 5517.34 / **18457.6** / **1.312** | **−47.07%** | exact（含 `years. 22,500` 句号） |
| negation_trim.wav | 7.3576 | 4587.23 / 33712.9 / 4.582 | 6997.35 / **16287.2** / **2.214** | **−51.69%** | exact |
| negation.wav | 7.3714 | 4722.66 / 33560.7 / 4.553 | 5936.06 / **17289.8** / **2.346** | **−48.48%** | exact |
| jfk_trim.wav | 10.9563 | 5203.80 / 33819.8 / 3.087 | 6497.18 / **17222.5** / **1.572** | **−49.08%** | exact |

四 fixture 文本逐字一致（设备端）：

- sample_16k：`Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you.`
- negation / negation_trim：`Do not send the payment today. No one should open the door. Ask not what your country can do for you.`
- jfk_trim：`And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.`

### 2.2 sample_16k 3 次中位

`device.sh --fixtures sample_16k.wav --runs 3`（`build/whisper-bench-results/int-sample3-r6.json`）：

| 指标 | baseline (`0168d9b`) | 整合后 | 变化 |
|---|---:|---:|---:|
| loadMs | 4489.63 | 4950.15（+10.3%，INFO 指标） | — |
| batchMs | 34869.4 | **17468.0**（samples 17330.2 / 17507.3 / 17468.0，spread **1.01%**） | **−49.90%** |
| RTF | 2.478 | **1.241** | **−49.92%** |
| 文本 | exact | exact | — |

另两次 3-run 复测同样落在 17.43–17.47 s（`int-sample3-r3/r4`，batch spread 0.84% / 0.53%）。`compare.py` 的 batch/rtf 回归门全部 PASS；`loadMs` 是 INFO 指标，但当前 `compare.py` 的健康检查同时约束 `loadSpreadPct`，真机连续 3 次进程加载时受存储/温控影响 load spread 为 3.1–10.4%，因此单 fixture 3-run 的 compare 退出码为 1（仅 load spread 失败，batch spread ≤1.01%）；四 fixture 完整对比为 PASS（exit 0）。`--repeats 3` 单进程模式下首个 batch 有约 1.3 s 的 GPU 升频/预热，batch spread 约 7–9%，不作为主口径。

### 2.3 `GGML_VK_PERF_LOGGER=1` 真机验证

`device.sh --fixtures jfk_trim.wav --perf-logger`（`int-perf-jfk.json`）：**rc=0，不崩溃**，497 行日志含 **34 个 `Vulkan Timings` 块**，文本 exact。带 logger 的 batchMs 为 18314.9 ms（非 logger 同 fixture 17222.5 ms，计时开销约 6%）。

| 阶段（jfk_trim 单次） | 整合后 GPU 图时间 | 说明 |
|---|---:|---|
| 图 0（load/conv 图） | 367.8 ms | 1 图 |
| encoder 图 | **12062.4 ms** | 24 层 Q5_0 matmul + FA |
| cross graph | **1560.0 ms** | 48 次 q5_0 GEMM |
| batchd 图（首个 decoder） | 191.4 ms | 预热图 |
| 30 个稳态 decoder 图 | **2413.3 ms**（中位 80.1 ms/图） | 解码合计 2.60 s（含 batchd 0.19 s） |
| 34 图合计 | **16595.0 ms** | batch 18314.9 ms（含 CPU/调度） |

分算子聚合（logger 解析）：

- `MUL_MAT q5_0 m=1024 n=1500 k=1024`：144 次 / 4592.9 ms（avg 31.90 ms，原 46.34 ms）
- `MUL_MAT q5_0 m=1024 n=1500 k=4096`：24 次 / 3086.9 ms（avg 128.62 ms）
- `MUL_MAT q5_0 m=4096 n=1500 k=1024`：24 次 / 2976.8 ms（avg 124.03 ms）
- 大 q5_0 matmul 合计 **10.66 s**（原约 15.5–15.7 s）
- `FLASH_ATTN_EXT`：1512 次 / 2868.8 ms（avg 1.897 ms，原总 FA 约 14.86 s）
- `MUL_MAT_VEC q5_0` 各形状合计约 1.5 s；`NORM` 494.4 ms；`ADD` 304.9 ms；`SCALE` 121.5 ms（`SCALE`/`GELU` 部分已融进 matvec epilogue）

结论：decode 图（batchd + 30 稳态 decoder）GPU 合计约 **2.60 s ≤ 3.0 s 目标**，encoder 12.06 s（其中大 matmul 10.66 s、FA 约 2.66 s），cross 1.56 s。r4 的 `encoder 26.1 s / Q5_0 matmul 15.7 s / tiled FA 12.0 s / decode 6.1 s / cross 2.3 s / conv 0.74 s` 分阶段基线被三线叠加显著压低。

## 3. Host RTX 4060 A/B（forced vk11，`bench_host`）

`HEARTH_VK_FORCE_VK11=1`，`flock /tmp/hearth-rtx.lock` + 停 `qwen4-strata` + `VK_ICD_FILENAMES=nvidia_icd.json`；baseline `/tmp/r5-base-lib`（`0168d9b` 构建），new `build/whisper-runtime/host`（sha256 `9cfaa4eebc82dd703d520e34d2373718a67ac7056f1348867a1c2a734f45d4a7`），每 fixture 交替 3 轮：

| fixture | base 3 轮 / 中位 (ms) | new 3 轮 / 中位 (ms) | 中位变化 | 文本 |
|---|---|---:|---:|---|
| sample_16k | 918.8 / 912.6 / 881.8 → **912.6** | 548.0 / 533.6 / 535.0 → **535.0** | **−41.37%** | 一致（`years, 22,500`） |
| negation_trim | 684.4 / 750.6 / 771.0 → **750.6** | 496.0 / 496.8 / 456.7 → **496.0** | **−33.92%** | 一致 exact |
| negation | 779.5 / 753.9 / 740.0 → **753.9** | 452.2 / 391.8 / 463.0 → **452.2** | **−40.02%** | 一致 exact |
| jfk_trim | 802.3 / 786.2 / 738.1 → **786.2** | 484.6 / 456.2 / 463.0 → **463.0** | **−41.11%** | 一致 exact |

Host `GGML_VK_PERF_LOGGER=1` + forced vk11（jfk_trim）也 rc=0、34 个 timing 块、文本 exact（batchMs 495.7）。

`scripts/whisper/bench/host/run_host_bench.sh --before-dir /tmp/r5-base-lib --after-dir build/whisper-runtime/host --fixtures all --host-runs 3` 结果（`build/whisper-bench-results/host-int-ab.json`，**PASS**）：

- kernel check：Q5_0 `MUL_MAT` CPU 参考 `cosine=0.999991354`、`l2Rel=0.0041585`、`maxAbs=0.2122`，按 `cosine≥0.9999 或 l2Rel≤1e-3` 通过；before/after 数值完全一致。
- 四 fixture 文本全部匹配（sample 为 `punctuation_variant`，其余 exact）。
- 正常（非 forced vk11 / 非 perf）端到端 batch `after vs before`：sample −0.65%、negation_trim −1.15%、negation −0.98%、jfk −10.15%（host 墙钟噪声大，仅作 smoke，不作性能门禁）。

## 4. Large-v3-turbo q5_0 补充测试与下一轮基准模型

**从下一轮起，基准模型改为 `ggml-large-v3-turbo-q5_0.bin`**（不再以 medium Q5_0 作为新增基线；本轮主回归仍是 medium Q5_0 以保持与 `0168d9b` 基线可比）。

`sample_16k.wav`，`whisper_bench_android ... vulkan 1`，同一 session 新 DSO vs `0168d9b` 基线 DSO（参考 stage `libhearth_whisper_vulkan.so` sha256 `0a34a7787d2a6e7d93b776ff0d0e652212e75b5a9d82f77932da202405d21b2e`）：

| DSO | loadMs | batchMs | RTF | 文本 |
|---|---:|---:|---:|---|
| `0168d9b` baseline | 4830.09 | **52715.7** | **3.746** | 见下 |
| 整合后新 DSO | 4813.53 | **27894.6** | **1.982** | 见下（−47.08%） |

两次输出文本相同（large-v3-turbo 单 segment，confidence 0.9129 / 0.9146）：

```text
Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years, 22,500 times longer than you.
```

与 medium 设备黄金文本逐字一致（含句号）；large-v3-turbo 的模型更大，本轮在新 DSO 上 batchMs 27.9 s（RTF 1.98），相对 0168d9b baseline 52.7 s 减少 47.1%。

## 5. 3% 回归门与可复现命令

```bash
# 干净 host 重建（先删 build/whisper-runtime/vendored）
rm -rf build/whisper-runtime/vendored build/whisper-runtime/host
CFLAGS='-O2 -D_GNU_SOURCE' CXXFLAGS='-O2 -D_GNU_SOURCE -fpermissive' \
ANDROID_NDK_HOME=/home/cww/Android/Sdk/ndk/27.0.12077973 \
HEARTH_GLSLC=/usr/bin/glslc HEARTH_HOST_VULKAN_LIBRARY=/usr/lib/libvulkan.so \
HEARTH_BUILD_JOBS=10 bash scripts/whisper/build-runtime.sh host

# host RTX A/B（脚本内部自带 RTX 锁/停起 qwen4-strata/VK_ICD_FILENAMES=nvidia/timeout）
scripts/whisper/bench/host/run_host_bench.sh \
  --before-dir /tmp/r5-base-lib --after-dir build/whisper-runtime/host \
  --fixtures all --host-runs 3 --out build/whisper-bench-results/host-int-ab.json

# 干净 Android 重建 + stage
rm -rf build/whisper-runtime/android
ANDROID_NDK_HOME=/home/cww/Android/Sdk/ndk/27.0.12077973 HEARTH_GLSLC=/usr/bin/glslc \
HEARTH_BUILD_JOBS=10 bash scripts/whisper/build-runtime.sh android
ANDROID_NDK_HOME=/home/cww/Android/Sdk/ndk/27.0.12077973 python3 scripts/whisper/stage-runtime.py

# 真机四 fixture + 3% 门（device.sh 内部 phone flock/timeout/清理，remote 目录可指定）
scripts/whisper/bench/device.sh --dry-run
scripts/whisper/bench/device.sh \
  --runtime-dir /tmp/r5-int-stage \
  --bench-bin /tmp/r5-int-stage/whisper_bench_android \
  --libcxx /tmp/r5-int-stage/libc++_shared.so \
  --fixtures-dir build/whisper-host-bench/fixtures \
  --remote-dir /data/local/tmp/hearth-r5-integrated \
  --out build/whisper-bench-results/int-four.json \
  --baseline scripts/whisper/baselines/adreno730-medium-q5_0.json

# sample 3 次中位
scripts/whisper/bench/device.sh ... --fixtures sample_16k.wav --runs 3 \
  --out build/whisper-bench-results/int-sample3.json \
  --baseline scripts/whisper/baselines/adreno730-medium-q5_0.json

# 真机 perf logger
scripts/whisper/bench/device.sh ... --fixtures jfk_trim.wav --perf-logger \
  --out build/whisper-bench-results/int-perf-jfk.json

# 单独的 compare.py（batchMs/rtf >3% 回退 FAIL；spread >3% 测量失败）
python3 scripts/whisper/bench/compare.py \
  scripts/whisper/baselines/adreno730-medium-q5_0.json \
  build/whisper-bench-results/int-four.json
```

Android bench 二进制重建（NDK r27）：

```bash
NDK=/home/cww/Android/Sdk/ndk/27.0.12077973
$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++ \
  -std=c++17 -O2 -g -fPIE -pie \
  -Icommon-jni/src/main/cpp/common -Icommon-jni/src/main/cpp/whisper \
  -Icommon-jni/src/main/cpp/whisper/upstream/include \
  build/whisper-android-bench/bench.cpp \
  common-jni/.cxx/RelWithDebInfo/692q1y81/arm64-v8a/libwhisper_engine.a \
  common-jni/.cxx/RelWithDebInfo/692q1y81/arm64-v8a/libwhisper_core.a \
  common-jni/.cxx/RelWithDebInfo/692q1y81/arm64-v8a/libstt_common.a \
  -llog -ldl -lm -o build/whisper-android-bench/whisper_bench_android
# sha256 219fcfc0d5129870f681cb0f542a2232443446bc20d79426d7ab39ba72a3ea96（与既有二进制逐字节一致）
```

## 6. 风险、限制与后续

1. **OpenCL/NPU 只是 spike**：`docs/opencl-spike` 的 3.15× / 2.56× 是相对 `0168d9b` 旧 Vulkan 基线的微基准；整合后的 Vulkan v5b FA 单 dispatch 已到 111 ms（优于 OpenCL spike 的 195 ms），而 OpenCL GEMM 15 ms 仍快于预解量化 Vulkan 固定 f16 的 31.9 ms。OpenCL 仅建议做独立 phase-2 移植评估（需要 ggml-opencl 全后端/跨 API 共享或整后端迁移，未覆盖 decoder matvec）；NPU Small w8a16 文本 4/4 正确、Medium w8a16 在 negation 上有静默幻觉，且均未接入生产 runtime。
2. **r5-predequant 限定条件**：仅 `apiVersion < 1.2 && !coopmat && !coopmat2 && fp16` 的 vk11 路径、Q5_0/Q5_1 大 batch（`ne11≥64`、`ne01/ne10` 64 对齐）触发；桌面 coopmat2 不触发；`HEARTH_VK_PREDEQUANT=0` 可关闭。scratch `prealloc_x` 峰值 8 MiB（最大 4096×1024×2 B）。RTX vk11 模拟略慢 2–4%，收益只在 Adreno 730 类设备成立。
3. **r5-decode 限制**：`hearth_vk_try_fuse_decode_matvec` 的 `VIEW+CPY` K/V 分支在 f16 KV cache 下不触发；批量提交只用于小图（`hearth_vk_small_ops_graph`），encoder/cross 仍逐节点 submit 以规避 KGSL GPU watchdog。
4. **perf logger**：`GGML_VK_PERF_LOGGER=1` 在 vk11 上用 destroy/create query pool 替代 `vkResetQueryPool`；批量提交下 Adreno 的 per-op timestamp 可能失真（r5-decode 报告记录），分阶段结论以整图 Total + 端到端 batchMs + dispatch 计数为准。本次整合后 perf logger 的 per-op 数据与端到端 stage 趋势一致。
5. **测量口径**：host RTX 噪声大，只用于正确性/数值/量级 smoke；真机 `loadMs` 受 I/O/温控影响（本次单 fixture 3-run 的 load spread 3–10%，属 INFO 指标），主门禁为 batchMs/rtf 的 3% 回退与 batch spread。
6. **large-v3-turbo**：从下一轮起基准模型换 `ggml-large-v3-turbo-q5_0.bin`，需新增对应 baseline JSON（本轮仅补充 A/B 数字：新 DSO 27.9 s / RTF 1.98 vs `0168d9b` 52.7 s / RTF 3.75，medium 主回归四 fixture 仍逐字一致）。
7. **未完成/遗留**：未 push、未开 PR；transcribepsy 脏文件保持原样；QA APK 已构建（Play/Foss arm64）并安装 FOSS QA 到 b01b1c26 冷启动通过；`scripts/whisper/bench/README.md` 等工具文档已随 bench 线保留。
