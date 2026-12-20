# Whisper benchmark baselines

本目录存放 Whisper Vulkan 的可回归基线 JSON：

| 文件 | 内容 |
|---|---|
| `adreno730-medium-q5_0.json` | 真机 Adreno 730（`b01b1c26`）上 medium Q5_0 四 fixture 计时/文本 + r4 分阶段 ms + host RTX 参考值 + 黄金转录 |
| `README.md` | schema 说明与 3% 回归门规则 |

## 数据来源与完整性

- 基线 commit：`0168d9b`（`Ice0828/hearth-vk11-spike`，round-4 集成后的 trunk）。
- 模型：`/home/cww/Downloads/ggml-medium-q5_0.bin`，539,212,467 B，
  sha256 `19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f`。
- 四个 fixture 来自参考工作区
  `build/whisper-host-bench/fixtures/`，sha256 记录在基线 JSON 的 `fixtures.<name>.sha256`。
- 真机测量：`scripts/whisper/bench/device.sh`，Android DSO 由
  `scripts/whisper/build-runtime.sh android` 构建（commit 0168d9b + 仅影响
  `GGML_VK_PERF_LOGGER` 路径的 `whisper-perf-logger.patch`；非 perf-logger
  路径代码不变，实测与 r4 报告 shipped 0168d9b 数字一致）。
- `stagesMs`：拷贝自 r4 报告 §8.4 的 `HEARTH_PROFILE` 插桩测量（encoder 26.1 s /
  Q5_0 matmul 15.7 s / tiled FA 12.0 s / decode 6.1 s / cross 2.3 s / conv 0.74 s），
  不是本次脚本直接产出；perf-logger 交叉检查数值在 `perfLoggerCrossCheck` 中。
- host RTX 4060 参考值：r4 报告 §3 的中位数 + 本目录采集的 kernel check；
  宿主高负载时单次 `batchMs` 噪声可达 ±20–30%，仅作量级参考，不作为 3% 门禁。

## JSON schema

顶层：

```json
{
  "schema": "hearth-whisper-baseline-v1",
  "name": "adreno730-medium-q5_0",
  "commit": "0168d9b...",
  "collectedAt": "2026-12-19T...",
  "device": { "serial": "b01b1c26", "gpu": "Adreno (TM) 730", ... },
  "model": { "path": "...", "sha256": "...", "bytes": 539212467 },
  "fixtures": {
    "<fixture>.wav": {
      "sha256": "...",
      "audioDurationS": 14.071938,
      "loadMs": 5000.0,
      "batchMs": 34500.0,
      "rtf": 2.45,
      "batchSpreadPct": 0.5,
      "loadSpreadPct": 2.0,
      "text": "...", "golden": "...", "textMatch": "exact",
      "batchSamplesMs": [...], "loadSamplesMs": [...]
    }
  },
  "goldenTranscripts": { "<fixture>.wav": "..." },
  "stagesMs": { "conv": 742.2, "encoder": 26090.0, "cross": 2299.8,
                "decode": 6058.8, "matmul": 15700.0, "fa": 12000.0 },
  "perfLoggerCrossCheck": { ... },
  "hostRtx": { "gpu": "...", "fixtures": {...}, "kernelCheck": {...} },
  "commands": { ... },
  "notes": [ ... ]
}
```

`scripts/whisper/bench/device.sh` 写出的实测 JSON 使用
`schema: hearth-whisper-bench-v1`，`fixtures.<name>` 字段与基线同构
（`loadMs` / `batchMs` / `rtf` / `batchSpreadPct` / `text` / `textMatch`），
所以 `compare.py <baseline> <actual>` 可以直接比较；`device.sh --baseline FILE`
会自动调用 compare 并把结果写回实测 JSON 的 `baselineDiff`。

## 3% 回归门规则（`compare.py`）

1. **回归**：对每个共同 fixture 的 `batchMs`、`rtf` 计算
   `delta% = (actual - baseline) / baseline * 100`。任一 `delta% > 3.0%`
   即判失败（exit 1）。`loadMs` 默认只展示为 `INFO`（模型加载受页缓存/I/O
   抖动影响，r4 观测 ~5–10% 漂移，本次实测 4.49 s vs 5.18 s）；需要时加
   `--gate-load` 也会把 `loadMs > 3%` 判失败。
2. **测量健康度**：`batchSpreadPct` 或 `loadSpreadPct`（同 fixture 多个样本的
   `(max-min)/median`）> 3.0% 即视为测量失败，需要重测（exit 1）。基线/实测
   任一侧超限都报错。
3. **文本**：实测 fixture 的 `textMatch` 为 `mismatch` 或 `passed=false`
   直接失败。黄金转录逐字匹配；唯一允许的标点差异是 `sample_16k.wav`
   的 host 端 `years, 22,500` ↔ 设备/黄金 `years. 22,500`（词序必须完全一致）。
4. 退出码：`0` = 通过；`1` = 回归/测量失败/文本失败；`2` = 输入 JSON 缺失。

## 怎么用

```bash
# 真机跑四 fixture 并和基线比（内部自带 phone flock；模型会被 push）
scripts/whisper/bench/device.sh \
  --baseline scripts/whisper/baselines/adreno730-medium-q5_0.json \
  --out build/whisper-bench-results/device.json

# 单独比较两份 JSON（输出人读表；可加 --json / --diff-out）
python3 scripts/whisper/bench/compare.py \
  scripts/whisper/baselines/adreno730-medium-q5_0.json \
  build/whisper-bench-results/device.json
```

更新基线时：在安静时段用 `device.sh --runs 3` 重测，确认 spread ≤ 3%，再更新
本目录 JSON 并记录日期/commit/命令。
