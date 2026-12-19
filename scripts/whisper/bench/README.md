# Whisper Vulkan benchmark tooling

三个入口：

| 文件 | 层级 | 作用 |
|---|---|---|
| `host/run_host_bench.sh` | L1 RTX 主机 | RTX 协议包裹 + 端到端 smoke（可 before/after DSO）+ 单算子 Q5_0 matmul CPU 容差校验，输出 JSON |
| `device.sh` | L2 真机 `b01b1c26` | 一条命令跑四 fixture、黄金文本比对、JSON + 基线 diff；`--dry-run` 不碰设备 |
| `compare.py` | 通用 | 读基线/实测 JSON，3% 回归门 + >3% spread 测量失败判定，输出人读表 |

## L1 host 微基准（`host/`）

```bash
# 先构建 host runtime（生成 build/whisper-runtime/host/libhearth_whisper_vulkan.so
# 和 whisper_gpu_smoke）
CFLAGS='-O2 -D_GNU_SOURCE' CXXFLAGS='-O2 -D_GNU_SOURCE -fpermissive' \
ANDROID_NDK_HOME=/home/cww/Android/Sdk/ndk/27.0.12077973 \
HEARTH_GLSLC=/usr/bin/glslc HEARTH_HOST_VULKAN_LIBRARY=/usr/lib/libvulkan.so \
HEARTH_BUILD_JOBS=10 bash scripts/whisper/build-runtime.sh host

# 运行（脚本内部：flock /tmp/hearth-rtx.lock、stop/start qwen4-strata+trap、
# VK_ICD_FILENAMES=nvidia_icd.json、timeout；调用者不用再包）
scripts/whisper/bench/host/run_host_bench.sh \
  --after-dir build/whisper-runtime/host \
  --before-dir /tmp/r5-base-lib \
  --fixtures all --host-runs 3 \
  --out build/whisper-bench-results/host.json
```

- `--before-dir` 可省略；提供时同一 `whisper_gpu_smoke` 二进制通过
  `LD_LIBRARY_PATH` 切换 baseline/candidate DSO，记录 `beforeFixtures` 与
  `abDeltaPct`。`whisper_gpu_smoke` 本身链接 CPU 参考（`libwhisper_cpu.a`），
  Vulkan 插件 `dlopen("libhearth_whisper_vulkan.so")` 走 `LD_LIBRARY_PATH`。
- 端到端：默认 `sample_16k.wav`（`--fixtures all` 跑四 fixture），每个 fixture
  `--host-runs` 次调用 `whisper_gpu_smoke`（每次 3 个 batch + worker final），
  校验 runtime 是 `Vulkan GPU: `、重复 batch 文本一致、batch/streamFinal 文本
  逐字匹配黄金转录（唯一允许 `years,`/`years.` 标点变体），统计 `batchMs`
  中位数与 spread。
- 单算子：`kernel_check.cpp` 动态链接同一 DSO，用 ggml C API 在 CPU 与 Vulkan
  后端各跑一次 `Q5_0 MUL_MAT`（M=1024,N=32,K=1024，权重按 ggml Q5_0 量化），
  比较输出 cosine 与相对 L2；容差 `cosine >= 0.9999 或 l2Rel <= 1e-3`。
  输出字段：`cosine`、`l2Rel`、`maxAbs`、`cpuMs`、`gpuMs`、`passed`。
- 退出码：0 = 文本与数值容差全部通过；1 = 失败；2 = 环境/参数错误。
- 注意：host 墙钟受同机负载影响大（r4 记录 ±15–25%，本机其他 worker 并行时
  spread 可 >20%）；因此 host JSON 不做 3% 门禁，只验证数值/文本容差与
  量级，正式回归门禁在真机 `device.sh`。

## L2 真机脚本（`device.sh`）

```bash
# 默认值可用环境/参数覆盖；下面是本次基线/验收命令
scripts/whisper/bench/device.sh \
  --runtime-dir build/whisper-runtime/android \
  --bench-bin <ref>/build/whisper-android-bench/stage/whisper_bench_android \
  --fixtures-dir <ref>/build/whisper-host-bench/fixtures \
  --runs 3 --fixtures sample_16k.wav \
  --out build/whisper-bench-results/sample.json

# 看将执行的 adb 命令，不碰设备，退出码 0
scripts/whisper/bench/device.sh --dry-run

# 开 perf logger 采分算子计时
scripts/whisper/bench/device.sh --fixtures jfk_trim.wav --perf-logger

# 和基线比较（回归 >3% 则 device.sh 退出非 0）
scripts/whisper/bench/device.sh --baseline scripts/whisper/baselines/adreno730-medium-q5_0.json
```

- 所有 adb 调用内部统一走
  `timeout <outer> flock -w 900 /tmp/hearth-phone.lock timeout <N> adb -s b01b1c26 ...`，
  锁只在 adb 命令执行期间持有；调用者不需要也不应该再套 lock。
- 推送目录 `/data/local/tmp/hearth-r5-bench/`（`--remote-dir` 可改），结束
  `trap` 清理（`--keep-remote` 保留）。不安装 APK。
- 固定命令：`LD_LIBRARY_PATH=/data/local/tmp/hearth-r5-bench ./whisper_bench_android
  medium.bin <model-sha> <fixture> vulkan <repeats>`；`--runs N` 是独立进程
  重复次数（用于 loadMs/跨进程 spread），`--repeats N` 是 bench 内部 batch 重复。
- 文本比对：四 fixture 黄金转录在 `device_report.py` 中；逐字比较，唯一允许
  `sample_16k.wav` 的 `years, 22,500`（host 偶发）与黄金 `years. 22,500`
  （设备端）标点差异，输出 `textMatch: exact | punctuation_variant | mismatch`。
  任何其他字符差异或重复间文本不一致都判失败。
- `--perf-logger`：额外设置 `GGML_VK_PERF_LOGGER=1`，解析 stderr 的
  `Vulkan Timings:` 块（支持科学计数法），在 JSON 的 `perf.ops` 聚合每类
  op 的 `count/avgUs/totalMs`，`perf.graphTotalMsPerRun` 为各图总耗时之和。
- 输出 JSON 字段：顶层 `schema`、`kind`、`timestamp`、`commit`、`model`、
  `sha256`（dso/bench/libcxx）、`repeats/runs/perfLogger`、`fixtures`；每
  fixture 含 `sha256`、`audioDurationS`、`loadMs`、`loadSamplesMs`、
  `loadSpreadPct`、`batchMs`、`batchSamplesMs`、`batchSpreadPct`、`rtf`、
  `text`、`textSha256`、`golden`、`textMatch`、`passed`（可选 `perf`）。
- 手机离线/锁等待超时：清晰错误并以非 0 退出（`--dry-run` 仍返回 0）。
- 依赖：`build-runtime.sh android` 产出的 `libhearth_whisper_vulkan.so`、
  Android `whisper_bench_android` + `libc++_shared.so`（默认自动找
  `build/whisper-android-bench/stage/` 或同级参考工作区）、medium 模型、四个
  fixture。fixture/模型路径可用 `--fixtures-dir` / `--model` 覆盖。

## 3% 回归门（`compare.py`）

- `delta% = (actual-baseline)/baseline*100`，`batchMs` 或 `rtf` 任一
  `> 3%` → exit 1（`loadMs` 默认展示为 `INFO`，因为模型加载受页缓存/I/O
  影响；加 `--gate-load` 也会 gate `loadMs`）。
- `batchSpreadPct` 或 `loadSpreadPct > 3%`（基线或实测任意一侧）→ 测量
  失败，exit 1，需重测。
- 文本 `mismatch` / `passed=false` → exit 1。
- 例：`python3 scripts/whisper/bench/compare.py baseline.json actual.json`。
