# Hearth Whisper NPU（SNPE/QNN HTP v69）可行性 Spike 报告（item 94）

- 工作树：`/home/cww/orca/workspaces/Hearth/hearth-r5-npu`
- 分支：`Ice0828/hearth-r5-npu`（基线 `0168d9b`，本地 commit，未 push）
- 设备：`b01b1c26`（Redmi K60 / 23013RK75C / SM8475 / taro，Android 15 / SDK 35，HTP v69）
- 大文件目录（不入 git）：`/home/cww/Downloads/npu-spike/`、`/tmp/hearth-npu/`
- 结论：**绿灯**（Whisper-Small-Quantized w8a16 与 Medium-Quantized w8a16 的预编译 v69 QNN 图
  都在 HTP v69 上真实执行；encoder 0.09 s / 0.24 s，远低于 ≤5.2 s 绿灯线）
- 状态：2026-12-19 完成；设备目录已清理

## 预测（动手前，2026-12-19 01:00）

- **预计可行路径**：③ + ④。不从零下载安装 QAIRT SDK，也不依赖 Qualcomm AI Hub Workbench 账号：
  1. 用 Qualcomm AI Hub 公开 S3 上 **已预编译好** 的 `qualcomm/Whisper-Small-Quantized` v0.69.0
     `precompiled_qnn_onnx` w8a16 包，目标芯片 `qualcomm-snapdragon-8gen1`（SM8450/SM8475，HTP v69，
     QAIRT 2.51.0）；或 BricksDisplay/whisper-small-qnn 的同源 repack（v0.67.0）。
  2. 运行时用 Maven Central 公开的 `com.microsoft.onnxruntime:onnxruntime-android-qnn`（自带
     QNN EP 的 `libonnxruntime.so`，无需登录）+ `com.qualcomm.qti:qnn-runtime` AAR（提供
     `libQnnHtp.so`、`libQnnHtpV69Stub.so/Skel.so`、`libQnnSystem.so`）。
  3. 在 shell（`/data/local/tmp`）下直接跑交叉编译的 arm64 CLI，复用社区
     `thedevguy/whisper-htp-android` 的固定形状 KV-cache decode 与 log-mel 前端（MIT），
     只需按 `--lang en` 改 prompt；如果 shell dlopen/namespace 受阻，再退回小测试 APK（自有包名）。
- **延迟预测**：Whisper-Small w8a16 encoder 在 HTP v69 上约 **0.5–1.5 s**（相对 Vulkan medium
  encoder 26.1 s 约 20–50×，远超 ≤5.2 s 绿灯线）；decoder 约 **8–20 ms/token**（几十 token 总计
  0.5–1.5 s），整段 sample_16k 约 1–3 s，RTF 约 0.1–0.25。预计精度：clean fixtures 文本与
  medium Q5_0 / Vulkan 结果基本一致，允许少量标点/词差异（w8a16 量化，模型从 medium 换成 small）。
- **最大风险（按概率）**：
  1. 预编译 context binary（QAIRT 2.51）与 Maven 可用 QNN runtime 版本不匹配；
  2. shell 域下 `dlopen` `/data/local/tmp` 的 libonnxruntime/QNN 库或 FastRPC/skel 路径受限；
  3. w8a16 精度不达标，或 small 对 sample_16k 出现不同文本；
  4. 只能拿到 encoder/decoder 中之一或模型尺寸超出设备 HTP 内存。
- **预计红灯条件**：如果上述预编译 v69 二进制全部无法在当前 ROM 的 FastRPC/HTP 上加载，且
  QAIRT SDK 下载/账号不可得，则本 spike 记红灯（证据：具体 QNN 错误 + 缺失组件）。

## 1. 结论摘要（实测）

| 项 | Vulkan 1.1 基线（medium Q5_0, Adreno 730） | NPU HTP v69：Small w8a16（high_performance） | NPU HTP v69：Medium w8a16（high_performance） |
|---|---:|---:|---:|
| encoder（sample_16k） | **26.1 s** | **0.093 s** 中位（首跑 0.126 s；burst 0.079 s） | **0.241 s** 中位（首跑 0.260 s；burst 0.225 s） |
| decoder（sample_16k, 35 步/31 token） | **6.1 s** | **0.820 s** 中位（23.4 ms/token；burst 0.422 s / 12.1 ms/tok） | **2.070 s** 中位（59.1 ms/token；burst 1.263 s / 36.0 ms/tok） |
| 合计（含 CPU log-mel ~0.27 s） | batchMs **34.60 s**（RTF 2.46） | **1.18 s**（RTF **0.084**） | **2.57 s**（RTF **0.183**） |
| 四 fixture 文本 | 4/4 正确 | **4/4 正确**（仅 `Mother Nature`→`mother nature` 大小写） | **2/4 正确**（sample_16k、jfk_trim 正确；negation/negation_trim 幻觉） |
| 首跑初始化（加载 context binary→HTP） | — | 0.65–0.72 s | 1.54–2.16 s |

- **绿灯判定**：绿灯线 encoder ≤ 5.2 s。Small 实测 **0.093 s**（约 56× 低于阈值，相对 Vulkan medium 基线
  26.1 s 快 **281×**）；Medium w8a16 实测 **0.241 s**（相对 Vulkan medium 26.1 s 快 **108×**）。均满足。
- 注意模型档位：Vulkan 基线是 medium Q5_0，NPU small 是 small w8a16（模型不同）；Medium w8a16 与
  Vulkan medium 同档位（但量化/图优化不同：AI Hub 做的 w8a16 + SHA/conv 图 vs ggml Q5_0），encoder
  241 ms vs 26.1 s 是更可比的口径。
- 精度：**推荐 Small w8a16**（4/4 正确，sample_16k 与 medium 输出逐 token 相同）。Medium w8a16 在两条
  negation 短音频上给出了 Whisper 典型的静音幻觉 `[MORE MUTTERING]` / `[MORE MUMBLING]`
  （no_speech 概率 0.7855 / 0.7768，avg_p 0.359 / 0.440；对比 Small 的 no_speech 0.2285 / 0.1019）。
  这是 Medium w8a16 包本身的精度风险，需要在 P7 前用更多样本/消融（或试 float Medium，官方也有 v69
  包，zip 1.517 GB，未测）确认。
- 性能模式：AI Hub 页面参考值（Snapdragon 8 Gen 1 w8a16：Small encoder 81.7 ms / decoder 9.6 ms；
  Medium encoder 237.8 ms / decoder 30.0 ms）与我们的 **burst** 实测吻合（Small 78.7 ms / 12.1 ms；
  Medium 225.2 ms / 36.0 ms）。`high_performance` 下 encoder 只慢 10–20%，decoder 慢约 1.5–2×。
  社区经验：连续字幕不要用 `burst`（长时间会触发热保护），建议 `high_performance`。

## 2. 设备与工具链盘点（第 1 天）

完整原始输出见 `docs/npu-spike/notes/inventory.md` 与 `notes/*.txt`；设备脚本 `scripts/inventory_device.sh`。

- 设备/系统：SM8475（`ro.soc.model`）、`ro.board.platform=taro`、`ro.hardware=qcom`、Android 15/SDK 35，
  `/vendor/lib64` 有 `libSNPE.so`、`libSnpeHtpV69Stub.so`、`libSnpeHtpPrepare.so`、`libOpenCL.so`、
  `libcdsprpc.so`（public.libraries.txt 里含 `libSNPE.so`、`libcdsprpc.so` 等）；
  `/vendor/lib/rfsa/adsp` 有 `libSnpeHtpV69Skel.so`。
- **关键发现（最大潜在阻塞点已验证清楚）**：
  - 系统没有 `libQnnHtp.so` / `libQnnSystem.so` / `libQnnHtpV69Stub.so`；`/vendor/lib64/libQnnHtpAltPrepV69Stub.so`
    存在但 shell 无读权限（`ls: Permission denied`，SELinux/权限）。
  - 拉取 `/vendor/lib64/libSNPE.so`（10.5 MB）分析：`nm -D` **没有导出** `QnnInterface_getProviders` /
    `QnnSystemInterface_getProviders`，导出的是 669 个 `zdl::SNPE::*` C++ 符号；`strings` 中有
    `QNN API Version: 1.12.0`、`QnnContext_createFromBinary`、`file:///libQnnHtpV69SkelInternal.so?snpe_skel_handle_invoke...`
    等内部字符串。它是 SNPE 运行时，**不能直接当作 QNN EP 的 `libQnnHtp.so` 用**；QNN EP 必须自带
    `libQnnHtp.so`（Maven `qnn-runtime` AAR 提供，2.51.0 的 `libQnnHtp.so` 4.16 MB 导出符号已用 dlopen 探针确认）。
  - 系统 `libSnpeHtpV69Skel.so` 与 QNN 所需 `libQnnHtpV69Skel.so` 不同名/不同 ABI；QNN 的 V69 Stub/Skel
    从 AAR 自带（Stub 795 KB + Skel 13.18 MB），通过 `ADSP_LIBRARY_PATH` 指向所在目录加载。
  - Android linker namespace：shell 域不是 namespace-restricted，交叉编译的 `dlopen_probe` 可成功
    dlopen `/vendor/lib64/{libSNPE,libSnpeHtpV69Stub,libOpenCL,libcdsprpc,libadsprpc,libSnpeHtpPrepare}.so`；
    `libQnnHtpAltPrepV69Stub.so` 因无读权限失败（`dlopen failed: library ... not found`）。App 场景需按
    社区 README 在 manifest 声明 `<uses-native-library android:name="libcdsprpc.so" .../>`（本 spike 未建 APK）。
- **主机**：无现成 Qualcomm SDK（`/opt`、`~/.local/opt`、`~/Downloads`、`find /home/cww -maxdepth 4 ...` 无匹配）。
  Python 环境（系统 python3 / miniforge 3.14）均无 torch/onnx/onnxruntime/optimum/transformers/
  huggingface_hub/qai_hub；未安装任何 pip 包（不需要：模型是预编译 QNN 包，无需主机导出 ONNX）。
- **QAIRT / QNN SDK**：官方文档的 Direct Download 链接可 **不经登录** 下载 QAIRT Community SDK 2.43.0
  （`.../All/2.43.0.260128/v2.43.0.260128.zip`；GET Range 0-0 返回 HTTP 206，
  `content-range: bytes 0-0/1545361255`，1.44 GB，zip 头正确；同 URL 的 HEAD 返回 403）。本机是 Arch Linux
  （官方要求 Ubuntu 22.04），没有安装/运行 SDK converter；因预编译包已覆盖 v69，未走路径 ①。
- **AI Hub Workbench**：需要 Qualcomm ID + API token（`qai-hub` 0.61.0 可下载，但环境无
  `QAI_HUB_API_TOKEN`，未注册）。**但不需要 Workbench**：AI Hub Models v0.69.0 已为
  `qualcomm-snapdragon-8gen1` 发布 Small-Quantized / Medium-Quantized / Large-V3-Turbo-Quantized（w8a16）与
  Small/Medium（float）的 `precompiled_qnn_onnx` 和 `qnn_context_binary` 公开 zip，可直接下载。

### 路径判断

| 路径 | 结论 | 说明 |
|---|---|---|
| ① QAIRT 本地转换 ONNX→v69 context binary | 可用但未使用 | SDK 2.43.0 可免登录直下（1.44 GB）；主机 Arch 非 Ubuntu 22.04；没有自定义模型需求，未验证 converter。 |
| ② AI Hub Workbench 云端编译 v69 | 需要账号，未使用 | 官方支持 `qualcomm-snapdragon-8gen1`（v69）并可编译，但提交任务要 Qualcomm ID + API token；预编译 zip 已公开。 |
| ③ 现成预编译 v69 包 | **可行，主路径** | Small/Medium w8a16 的 `precompiled_qnn_onnx` zip 已在设备跑通；必须选 `8gen1`（v69）包，其他芯片包不能混用。 |
| ④ 自建 ORT + QNN EP + 系统 `libSNPE.so` | **可行，但必须自带 QNN runtime** | 系统 `libSNPE.so` 不能替代 QNN runtime；Maven 公开 AAR 提供 `libonnxruntime.so`（含 QNN EP）与 `libQnnHtp.so`/V69 Stub+Skel/`libQnnSystem.so`，无需登录。 |

## 3. 最小 demo 与可复现

- 源码/脚本（均已提交到 `docs/npu-spike/scripts/`）：
  - `npu_whisper_cli.cpp`：基于 `thedevguy/whisper-htp-android`（MIT）核心改写为 shell 可执行 CLI；
    支持 Small（12 层/12 KV heads）与 Medium（24 层/16 KV heads），打印 `INIT_MS`、`mel_ms`、`enc_ms`、
    `dec_ms`、`dec_steps`、`dec_ms_per_tok`、`tokens`、`avg_p`、`no_speech` 与 detokenize 文本。
  - `build_cli.sh`（NDK 27 交叉编译 arm64）、`fetch_url.py`（并行 Range 下载）、`setup_host.sh`（下载 AAR+
    AI Hub 模型+mel/vocab→构建→stage）、`device_run.sh`（flock+timeout push/run）、`cleanup_device.sh`、
    `inventory_device.sh`。
  - 运行时文件（未入 git）：`/home/cww/Downloads/npu-spike/whisper-small-8gen1-precompiled_qnn_onnx.zip`
    （sha256 `ef5ba936...9ac6`，285,206,900 B）、`whisper-medium-8gen1-precompiled_qnn_onnx.zip`
    （sha256 `81759c48...cf8f`，771,837,904 B）；AAR 与库 sha256 见 `notes/inventory.md` / 下方附录。
- 复现命令（主机 CPU + 真机协议：每条 adb 都 `flock /tmp/hearth-phone.lock` + `timeout`）：
  ```bash
  # 主机准备（只需一次；大文件放 /tmp/hearth-npu）
  bash docs/npu-spike/scripts/setup_host.sh /tmp/hearth-npu
  # 真机跑 4 个 fixture（Small w8a16，high_performance，3 次重复）
  bash docs/npu-spike/scripts/device_run.sh /tmp/hearth-npu sample_16k negation_trim negation jfk_trim
  # Medium w8a16（额外 push model_medium + 参数）
  #   --layers 24 --kv-heads 16 --logits-scale 0.0013388731749728322
  #   --eot 50257 --no-speech-id 50362 --vocab-size 51865
  # 结束清理
  bash docs/npu-spike/scripts/cleanup_device.sh
  ```
- 真机执行证据（logcat，`notes/htp-logcat-proof.txt`）：
  `remote_handle64_open: Successfully opened handle ... for file:///libQnnHtpV69Skel.so?qnn_2_51_0_skel_handle_invoke&_modver=1.0&_dom=cdsp on domain 3`
  与 `domain_deinit for domain 3: dev 8`；ORT 日志 `QNNExecutionProvider`。这确认计算发生在 cDSP/HTP v69，
  不是 CPU fallback。

## 4. 实测结果

设备 `b01b1c26` USB 直连；`--perf high_performance`（除标注 burst）；每 fixture 3 次运行
（`results/small_all4_runs3.txt`、`results/medium_all4_runs3.txt`；burst 单测在 `*_burst_sample.txt`）。

### 4.1 延迟（median of 3，单位 ms）

| 模型 / 模式 | fixture | encoder (首跑 / 中位) | decoder 总时长 | steps / tokens | ms/token | 备注 |
|---|---|---:|---:|---:|---:|---|
| Small w8a16 hp | sample_16k | 125.6 / **92.9** | **819.8** | 35 / 31 | **23.4** | RTF(enc+dec)=0.065，含 mel 0.084 |
| Small w8a16 hp | negation_trim | 119.5 / **94.6** | 704.2 | 28 / 24 | 25.1 | |
| Small w8a16 hp | negation | 110.6 / **93.6** | 743.6 | 28 / 24 | 26.6 | |
| Small w8a16 hp | jfk_trim | 109.1 / **94.0** | 630.8 | 29 / 25 | 21.8 | |
| Small w8a16 burst | sample_16k | 83.0 / **78.7** | **421.9** | 35 / 31 | **12.1** | 峰值，不建议连续字幕 |
| Medium w8a16 hp | sample_16k | 260.0 / **241.1** | **2070.3** | 35 / 31 | **59.1** | 同档位对比 Vulkan medium；RTF(enc+dec)=0.164，含 mel 0.183 |
| Medium w8a16 hp | negation_trim | 254.0 / **238.9** | 656.8 | 12 / 8 | 54.7 | 幻觉输出 |
| Medium w8a16 hp | negation | 248.7 / **219.6** | 625.2 | 12 / 8 | 52.1 | 幻觉输出 |
| Medium w8a16 hp | jfk_trim | 248.7 / **237.4** | 1269.0 | 26 / 22 | 48.8 | 缺逗号 |
| Medium w8a16 burst | sample_16k | 235.8 / **225.2** | **1262.8** | 35 / 31 | **36.0** | |
| AI Hub 参考（8 Gen 1） | — | Small 81.7 / Medium 237.8 | — | — | Small 9.6 / Medium 30.0 | 与 burst 口径接近 |

- 初始化：INIT（QNN context binary 加载/图准备到 HTP）Small 0.65–0.72 s，Medium 1.54–2.16 s；
  这是每次进程启动一次性成本，P7 可常驻 session。
- CPU log-mel：约 205–330 ms（4 线程，Small/Medium 同前端 80×3000），可继续优化或与采集并行。
- 解码 35 步包含 4 个 prompt step（SOT/en/transcribe/notimestamps）+ 31 个生成 token；ms/token 为
  35 步平均。Vulkan 基线的 decode 6.1 s 是整段 sample_16k（medium Q5_0）。
- 第一次运行后运行时间略有漂移（Medium decoder 47→59 ms/tok，可能热/频率），报告取中位。

### 4.2 文本对比（NPU vs 期望 / Vulkan 基线）

| fixture | 期望（Vulkan medium Q5_0 输出） | NPU Small w8a16 | NPU Medium w8a16 |
|---|---|---|---|
| sample_16k | Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. 22,500 times longer than you. | **仅大小写差异**：`…Others call me mother nature. …`（其余逐词一致） | 同 Small（`mother nature`） |
| negation_trim | Do not send the payment today. No one should open the door. Ask not what your country can do for you. | **逐字一致** | ❌ `[MORE MUTTERING]`（8 tokens，no_speech=0.7855，avg_p=0.359） |
| negation | Do not send the payment today. No one should open the door. Ask not what your country can do for you. | **逐字一致** | ❌ `[MORE MUMBLING]`（8 tokens，no_speech=0.7768，avg_p=0.440） |
| jfk_trim | And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country. | **逐字一致**（含逗号） | 词全对，缺 2 个逗号（`And so my fellow Americans ask not …`） |

- Small w8a16 的 4 fixture token 序列完全确定（3 次重复一致）；sample_16k 的 token 序列与 Medium
  w8a16 完全相同。
- Medium w8a16 的 negation 幻觉与 no_speech 概率升高一致（接近 0.8）；这是 AI Hub 预编译 w8a16
  模型/量化在该音频上的行为，不是 CLI 解码崩溃（首次运行和 3 次重复完全一致）。Small 更稳，建议
  P7 以 Small 为主；若必须 medium 精度，先评估 Whisper-Medium（float）v69 预编译包（1.52 GB，未测）。

## 5. 复现与证据清单

- 结果原始输出：`docs/npu-spike/results/{small_all4_runs3,medium_all4_runs3,small_burst_sample,medium_burst_sample,medium_sample_try1}.txt`
  以及 `/tmp/hearth-npu/results/`。
- 设备盘点：`docs/npu-spike/notes/inventory.md`、`notes/{props,rfsa,snpe_strings,vendor_etc}.txt`、
  `notes/htp-logcat-proof.txt`、`notes/logcat-npu-jfk.txt`。
- 关键 hash（sha256）：Small zip `ef5ba936f02f8d7731151769d8f44ad8c6990435265039fdaf87b11178aa9ac6`；
  Medium zip `81759c4845f446a60de7f016867940d03820a448bff6243bf30aad459850cf8f`；
  ORT AAR 1.27.0 `d814a4927c78439da4fe599866c980ea853c2d3ecbb7078f897d559d63ccc872`；
  qnn-runtime AAR 2.51.0 `6388face1d5aa5e8958d745e5a547e92b5bec6fc332dfb1b438b1e17ffa02861`；
  最终 CLI 二进制 `36b9c654c21f3abb104fef7305c4d5357423ca2248c0856f4cd277456f2b3e52`（92,584 B）。
- 阻塞/失败证据（路径探索，非最终阻塞）：
  - 系统 `/vendor/lib64/libQnnHtpAltPrepV69Stub.so`：shell 读/加载失败 `Permission denied` /
    `dlopen failed: library ".../libQnnHtpAltPrepV69Stub.so" not found`。
  - 系统无 `libQnnHtp.so`/`libQnnSystem.so`；`libSNPE.so` 无 `QnnInterface_getProviders` 导出（`nm -D` 无结果）。
  - QAIRT 2.53.40 直链 404；2.43.0 直链 HEAD 403 但 GET Range 206（可无登录直下 1.44 GB）。
  - S3 单连接大文件下载约 10 MB 时 `curl: (56) Unexpected TLS EOF (missing close_notify)`；用
    8–12 并发 4 MB Range 解决（脚本 `fetch_url.py`），非阻塞。
- 清理：`/data/local/tmp/hearth-r5-npu` 已 `rm -rf`，验证 `ls: ... No such file or directory`；未安装/覆盖
  任何 APK，未改系统设置，未碰 `scripts/whisper/**`、`common-jni/**`、`app/**` 或 Gradle 文件。

## 6. 复盘卡

- **问题**：Vulkan 1.1（Adreno 730）上 Whisper medium Q5_0 encoder 26.1 s、RTF 2.46，远非实时；
  SM8475 的 Hexagon HTP v69 能否用预编译 QNN 模型把 encoder 压到 ≤5.2 s 并端到端跑完 fixture？
- **假设**：AI Hub v0.69 已提供 `snapdragon-8gen1` (v69) 的 `precompiled_qnn_onnx` w8a16 包；ORT 的
  QNN EP（Maven `onnxruntime-android-qnn` 1.27.0）加载 Maven `qnn-runtime` 2.51.0 的 `libQnnHtp.so` +
  V69 Stub/Skel + `libQnnSystem.so` 即可，无需 Qualcomm 账号、QAIRT SDK 安装或系统 `libSNPE.so`；在 shell
  下用静态交叉编译的 CLI 可直接 dlopen 这些库并跑通。
- **改动**：新增 `docs/npu-spike/scripts/`：`npu_whisper_cli.cpp`（复用 whisper-htp-android 固定 KV-cache
  解码 + log-mel，参数化 Small/Medium/量化参数）、下载/构建/stage/真机运行/清理/盘点脚本；未改产品代码。
- **实测**：Small w8a16 4/4 fixture 文本正确，encoder 中位 92.9 ms（相对 Vulkan 26.1 s 281×），decoder
  23.4 ms/token，总 1.18 s/RTF 0.084；Medium w8a16 encoder 241.1 ms（108×），decoder 59.1 ms/token，但
  两条 negation fixture 幻觉；logcat 证实 FastRPC 打开 `libQnnHtpV69Skel.so` on cdsp（domain 3）。
- **结论**：**绿灯**；主推 Whisper-Small-Quantized w8a16（v69 预编译，走 Maven ORT QNN EP 路线）。
- **可迁移**：这套“Maven 预编译 QNN 包 + AAR runtime + EPContext ONNX + 固定形状 KV-cache”方式不依赖
  Qualcomm 账号/QAIRT 安装，可复用于其它 AI Hub 有 v69 预编译包的语音模型（Small/Medium/Turbo/Cohere
  等）；注意 context binary 必须按芯片/HTP 选包；`qnn-runtime` AAR 的许可（Qualcomm AI Hub Model License）
  与再分发条件需 owner/法务确认；连续字幕用 `high_performance` 而非 `burst`。

## 7. P7 集成工作量估计（若立项，约 5–7 人日 + owner 评审）

1. **依赖与资产打包（1–2 天）**：引入 Maven AAR 依赖或抽取最小运行库（`libonnxruntime.so` 21.1 MB +
   `libQnnHtp.so` 4.2 MB + V69 Stub/Skel 14.0 MB + `libQnnSystem.so` 4.1 MB ≈ 43 MB，按 ABI/许可审核），
   模型资产选择：Small w8a16 335 MB（推荐）或 Medium w8a16 901 MB；决定内置/下载/导入与 SHA256 校验；
   manifest 加 `uses-native-library libcdsprpc.so`；`useLegacyPackaging` 确保 skel 解压到 native dir 或设置
   `ADSP_LIBRARY_PATH`。
2. **JNI/适配层（1.5–2 天）**：把 `npu_whisper_cli.cpp` 核心（mel、encoder/decoder session、固定 KV
   decode、detokenize、no_speech/avg_p）收成 JNI/库接口；多线程/取消/错误透传；按语言设置 prompt
   （支持 99 语言 token，auto 检测可用 step0 语言分布）；处理 >30 s 窗口切分与 200-token 上限。
3. **后端选择/回退与模型管理（1–2 天）**：按 `ro.soc.model`/HTP 能力选择对应芯片 context binary
   （至少 v69：SM8450/SM8475；其它 Snapdragon 需要对应芯片包或回退 CPU/Vulkan）；非 Qualcomm 设备回退；
   模型许可/第三方声明；首次加载 ~0.7–1.9 s 的 UX/缓存策略；内存占用评估（Small ~335 MB 权重 + KV）。
4. **验证（0.5–1 天）**：四 fixture 文本与计时回归、QA APK `verify-release.py`、真机性能/温升、长音频
   与静音/幻觉门控（no_speech/avg_p）测试；无 NPU 设备的回退测试。

**风险**：① Small w8a16 4/4 正确但模型档位小于当前 medium Q5_0，需评估中文/多语种/噪声场景精度；
② Medium w8a16 在短 negation 上幻觉（已实测），若产品要 medium 档位需先解决（试 float Medium v69 包或
不同切窗/解码抑制）；③ `qnn-runtime` AAR 许可与 `libQnnHtpV69Skel.so` 再分发需审核；④ 固定 30 s 窗口、
200 decoder positions、无 timestamps/beam；⑤ APK/下载体积（335 MB/901 MB）与模型分发；⑥ burst 散热
限制（用 high_performance，必要时按设备调频/性能模式）；⑦ 仅实测 b01b1c26，其他 ROM 可能 SELinux/权限
限制 vendor 库加载（shell CLI 与 app 路径不同，app 需实测）。

**什么条件下会变红 / 变绿**：若后续不允许再分发 QNN runtime AAR 或 Small w8a16 精度不达产品线，
NPU 路线需降级/停止；若要自定义模型（如把现有 medium ggml 转 QNN）且 AI Hub 预编译不满足，则需走路径 ①：
下载 QAIRT SDK 2.43.0（已实测免登录可下 1.44 GB）并在 Ubuntu 22.04 主机做 ONNX→v69 context binary 转换，
届时可解除对 AI Hub 预编译芯片列表的依赖。

## 8. 参考来源与借用内容

- `thedevguy/whisper-htp-android`（MIT，GitHub）：`htp_whisper.cpp` 固定形状 KV-cache decode / QNN session
  设置 / 指标，`whisper_mel.cpp` log-mel 前端，`model-assets/{mel_filters.bin,whisper_vocab.json}`，
  `MainActivity.kt` 的 `ADSP_LIBRARY_PATH` 与 prompt 细节。本 spike  CLI 直接改写自这些代码（文件头注明）。
- Qualcomm AI Hub Models v0.69.0：`qualcomm/Whisper-Small-Quantized`、`qualcomm/Whisper-Medium-Quantized`、
  `qualcomm/Whisper-Large-V3-Turbo-Quantized` HF model card + `release_assets.json` + 公开 S3 预编译 zip
  （Apache-2.0 权重/模型）。
- `BricksDisplay/whisper-small-qnn`（HF）：同源 AI Hub repack、`static_io` 元数据、ORT QNN EP 版本要求说明。
- `hohmannc1/whisper-large-v3-turbo-qnn-android`（HF）：同路线 sm8450/… 模型包与运行时依赖说明。
- `coffeecatai/qnn-encoders`（HF）：qnn-v69 encoder-only 备选（未使用）。
- ONNX Runtime QNN EP 文档（onnxruntime-qnn `QNN-ExecutionProvider.md`）与 Maven Central 坐标
  `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.27.0`、`com.qualcomm.qti:qnn-runtime:2.51.0`。
- Qualcomm QAIRT 安装文档（`docs.qualcomm.com/doc/80-70029-15B/topic/qairt-install.html`）：Direct Download 链接。

## 9. 时间线

- 2026-12-19 01:00：完成初始预测（动手前）。
- 2026-12-19 01:01–01:06：设备/主机盘点、社区调研、下载 Small v69 预编译包与 Maven AAR、构建 CLI。
- 2026-12-19 01:07：Small w8a16 首次在 b01b1c26 跑通 sample_16k（enc 107.7 ms，文本正确）。
- 2026-12-19 01:08：四 fixture 全跑通（Small），logcat 确认 `libQnnHtpV69Skel.so` on cdsp domain 3。
- 2026-12-19 01:12–01:15：下载/实测 Medium w8a16（encoder 241 ms，sample/jfk 正确，negation 幻觉）；
  burst 对比；保存全部结果与证据。
- 2026-12-19 01:17：清理设备目录 `/data/local/tmp/hearth-r5-npu`；写报告、提交本地 commit。
