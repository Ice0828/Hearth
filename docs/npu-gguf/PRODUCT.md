# Hearth × Hexagon NPU Whisper 产品化（item 97）

日期：2026-12-19。上游：llama.cpp PR #34082（`hexagon-v69-support`，提交
`fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee`）；POC 记录见
`docs/npu-gguf/poc/REPORT.md`。目标设备：Redmi K60（`b01b1c26`，SM8475/Hexagon v69，
Android 15；HTP0，hvx 4 / hmx 1 / vtcm 8 MB）。

## 1. 结论

- 产品 Whisper 后端新增可选 ARM64 Hexagon NPU 运行时：`libhearth_whisper_hexagon.so`
  + `libggml*.so`（`libggml.so`、`libggml-base.so`、`libggml-cpu.so`、
  `libggml-hexagon.so`）+ DSP skeletons `libggml-htp-v69.so`、`v73`、`v75`、`v79`、
  `v81`、`v85`（pinned llama.cpp ggml-hexagon 支持、Hexagon SDK 6.7.0.0 有 qurt 库的
  全部代际），全部作为真实文件随 APK 的 ARM64 `jniLibs` 交付
  （`useLegacyPackaging = true`）。`libggml-hexagon.so` 运行时查询设备 HTP 版本并从
  自身目录加载对应 `libggml-htp-v<arch>.so`（`opt_arch`，支持范围 v69–v85）。
  **设备兼容性限制**：目前只有 v69 在 Redmi K60（SM8475）上实测验证；v73/v75/v79/
  v81/v85 已随包交付供运行时自动发现，但未在对应设备上验证。
- 默认 `AUTO`：**NPU → Vulkan → CPU** 自动回退；显式 `npu` / `vulkan` / `cpu`
  保留强制语义（失败时显式报错，不静默换后端）。测试/诊断强制开关：
  `HEARTH_WHISPER_ACCELERATION` 环境变量或
  `debug.hearth.whisper_acceleration` 系统属性（`auto` / `force-npu` /
  `force-vulkan` / `force-cpu`），优先级高于配置，测试结束必须清空。
- 模型格式不变：运行时直接读取 whisper.cpp legacy ggml `.bin`（不转 GGUF、无缓存、
  无预处理）；已验证 `ggml-medium-q5_0.bin`、`ggml-large-v3-turbo-q5_0.bin`。
- 设备端产品引擎（`whisper_engine.cpp` + 真实 JNI 引擎路径）batch 验证：
  - medium 四 fixture：文本与黄金一致（`sample_16k` 为允许的逗号/句号标点变体），
    NPU 1.91–2.14 s vs Vulkan 16.51–17.12 s（**约 8.0×**）；
  - large-v3-turbo 四 fixture：NPU 1.54–1.57 s vs Vulkan 27.56–27.77 s（**约 17.8×**）；
  - >60 s 多窗（64.77 s）：NPU 9.81 s 正确输出 18 段（30 s 窗口逻辑）；
  - 模型加载：NPU 4.55–5.20 s，Vulkan 4.27–4.83 s；
  - 回退：缺 Hexagon 插件 → Vulkan；缺对应 `libggml-htp-v<arch>.so` → NPU 初始化
    报错后 Vulkan；显式 `npu` 缺 HTP → `INIT=failed` + 明确错误（不静默成功）。
- 4 s 短窗（`audio_ctx≈224`）的流式质量现象**不是 NPU 数值退化**：同窗同参数下
  NPU/CPU/Vulkan 文本一致（详见第 6 节）；短窗截断本身会让三个后端产生相同的截断/
  hallucination。Hearth 既有 streaming 引擎的拼装 bug（finalize 缺
  `streamedBaseSamples` 偏移、finalize/promote 未统一去重、段边界未 clamp、空 finalize
  残留）已在 item 98 修复并通过确定性 host 测试（§6.3）。
- **重要修正（2026-12-19，item 98）**：旧版文档的「8 s promote 重测恢复黄金文本」是
  误读——那实际是 14.07 s 整段 batch finalize 解码，0 次 promote。本轮 1× 实时真
  promote 扫描显示 4/5/6/7/8 s 窗口（Vulkan/CPU/NPU 解码文本一致的前提下）**全部**
  无法达到黄金文本：8 s 最好但仍出现 `over 4.5 years.` 幻觉与重复句，medium 更差；
  VAD on/off 与 overlap 2 s 也未通过（§6.4）。
- **owner 已选定方案 1「VAD 停顿提交」并落地（item 98 续，§6.6）**：引擎流式路径
  （`enableVad && STREAMING`）用 20 ms 能量帧 VAD（item 98 默认 -40 dB、≥400 ms
  停顿、200 ms pre-roll / 200 ms post-context；item 108 起改为默认 -45 dB + 启动
  环境底噪标定（安静房有效阈值 ≈-40 dB）、≤8 s 最大窗口与 SpeechTuning 接线，
  见 §6.6）在自然停顿整段解码提交；新增
  `takeCommittedFinal()` → JNI → Kotlin → `CaptionEngineController` 接入，partial
  仅作预览，stop 时 flush 尾句。batch/离线与固定窗口路径行为不变。NPU 1× 实时
  turbo Q5_0：`long_64s` WER 0.000 / 15 段、`sample_16k` WER 0.000 / 4 段，无重复/
  幻觉/截断，时间戳单调且相邻不重叠；停顿闭合→提交 `queue_ms` 均值 591 / 492 ms
  （max 1105 / 512 ms）。固定 4–8 s 扫描仍全部失败（§6.4）。`>60 s` 无停顿仍显式
  失败、拒绝截断；medium/Vulkan/CPU 未重跑（§6.6）。

## 2. 架构与数据流

```
Kotlin WhisperEngine (common-jni)
  └─ nativeCreate/Init/Push/Finalize/TranscribeBatch...
       └─ engine_interface.cpp (JSON config; acceleration 校验 cpu|vulkan|auto|npu)
            └─ whisper_engine.cpp  (WhisperEngine::Impl)
                 ├─ WhisperRuntime::hexagon()
                 │    dlopen("libhearth_whisper_hexagon.so", RTLD_NOW|RTLD_LOCAL)
                 │    dlsym("hearth_whisper_hexagon_api_v1")
                 │    校验 HearthWhisperApi version/bytes/revision/所有函数指针
                 ├─ WhisperRuntime::vulkan()  (现有 r5 DSO，静态链接 ggml 0.9.2)
                 └─ WhisperRuntime::cpu()     (现有 CPU 实现)
                      └─ whisper_hexagon_plugin.cpp
                           ├─ 直接读 legacy .bin（verified loader callback）
                           ├─ mel (F32) → conv graph → encoder graph → cross KV graph
                           ├─ decoder step graph（prompt/prompt_past1，greedy）
                           ├─ HTP scheduler（ggml-backend）+ CPU 辅助算子
                           └─ 导出仅 hearth_whisper_hexagon_api_v1（version script）
```

- ABI：`common-jni/src/main/cpp/whisper/whisper_runtime_api.h` 的版本化 C 表
  `HearthWhisperApi`（`version=1`，20 个 whisper C API 函数 + `deviceDescription`）。
  插件不可见 GGML/JNI 符号；Vulkan DSO 独立静态链接 GGML，两者通过 `dlopen RTLD_LOCAL`
  与进程级保活共存，不互相链接、不 `dlclose`。
- HTP 图：`mel` 为图输入（按调用动态传 `audio_ctx`）；conv/encoder/cross/decoder
  图使用稳定张量形状（max 1500 encoder ctx、512 self KV、448 text ctx），避免每个
  streaming 窗口重新编译图。权重一次性放入 HTP/设备内存；`d_te`（Q5_0）保留 CPU
  GET_ROWS（HTP 不支持 Q5_0 GET_ROWS）。
- 数值：`-DANDROID_STL=c++_shared`（避免静态 libc++ typeinfo 跨 DSO 不匹配）；
  `-march=armv8.7a+fp16+dotprod+i8mm`、LTO；FA M=1 走 HVX 的补丁
  `patches/0001-hexagon-fa-m1-hvx.patch`（`opt_fa_m1_hvx`）在构建时从 pinned 源应用。
- 延迟初始化：模型加载（`whisper_init_with_params` 走 `ModelLoader` 回调）在
  `initialize()`；HTP 打开失败返回明确错误；推理失败（`whisper_full` < 0）在
  `AUTO` 下销毁当前上下文、换下一个候选后对**同一个音频窗口**重试，不丢音频。

## 3. 后端选择、回退与 UI/诊断

- `SttConfig.whisperAcceleration`：`CPU` / `VULKAN` / `AUTO` / `NPU`；默认 `AUTO`。
- `whisper_engine.cpp`：
  - `AUTO` 候选链 `{"npu","vulkan","cpu"}`；`npu` / `vulkan` / `cpu` 单候选；
  - `openBackend()` dlopen + API 校验；`activateCandidate()` 初始化；失败向上回退；
  - 推理阶段失败：`runInference()` 捕获 `whisper_full` 失败，`fallbackToNextBackend()`
    后重试同一窗口；`initialize()` 失败同理由 init 链回退；
  - 错误文本保留最近核心错误（截断 512 B），最终失败通过 `getLastError()` 暴露，
    不静默转空成功；
  - 运行描述来自 `deviceDescription()`：`Hexagon NPU: HTP0 (Hexagon) + CPU` /
    `Vulkan GPU: Adreno (TM) 730 + CPU`；日志 `Whisper acceleration requested=... resolved=...`。
- 测试开关：`HEARTH_WHISPER_ACCELERATION`（进程环境）或
  `debug.hearth.whisper_acceleration` 属性，值 `auto` / `force-npu` / `force-vulkan` /
  `force-cpu`（`npu|hexagon|force-npu|force-hexagon` 等价）。已验证 `force-vulkan`
  覆盖 `auto`、`force-npu` 覆盖显式 `vulkan` 配置；用完将属性置空。
- Kotlin/UI：
  - `WhisperAcceleration` 增加 `AUTO`、`NPU`；`SttTypes` 默认 `AUTO`；
  - `CaptionEngineController`：`cpu`（默认设置项）映射到 `AUTO`，`vulkan` 映射
    `VULKAN`；`engineLabel` 运行含 `Hexagon NPU` → `· NPU`，Vulkan → `· Vulkan`；
  - `SpeechAccelerationStore.choices(WHISPER)` 保持 `cpu/vulkan`（不改设置页选项）；
    NPU 通过 AUTO 自动启用；
  - Benchmark：`LocalBenchmarkRunner` 支持 `vulkan` / `npu` / `auto`；
    `BenchmarkExecutionMetadata` 识别 `hexagon npu: htp` 前缀 → `"npu"`；
    `BenchmarkResultsTable` GPU 过滤包含 `"npu"`；测试
    `BenchmarkExecutionMetadataTest`、`WhisperAccelerationTest` 覆盖。

## 4. 构建、打包与复现

脚本：`scripts/whisper/hexagon/{build-runtime.sh,stage-runtime.py,README.md,patches/}`。

- 固定工具链：NDK `27.0.12077973`（`ANDROID_PLATFORM=android-28`、
  `ANDROID_STL=c++_shared`、`ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON`）、Hexagon SDK
  `6.7.0.0` / Tools `21.0.04`（rootfs 来自
  `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`，amd64 manifest pin 在
  `stage-runtime.py` / README）。
- 构建（rootfs 用 bwrap 绑定，无需 Docker/root）：

```bash
HEARTH_HEXAGON_ROOT=/home/cww/Downloads/npu-gguf \
LLAMA_SRC=/home/cww/Downloads/npu-gguf/src/llama.cpp \
HEXAGON_ROOTFS=/home/cww/Downloads/npu-gguf/rootfs \
ANDROID_NDK_HOME=/home/cww/Android/Sdk/ndk/27.0.12077973 \
HEARTH_HEXAGON_BUILD=.../build-hearth-hexagon-product \
HEARTH_HEXAGON_OUT=.../out-hearth-hexagon-product \
  bash scripts/whisper/hexagon/build-runtime.sh
python3 scripts/whisper/hexagon/stage-runtime.py
```

- 构建目标：`htp-v69 htp-v73 htp-v75 htp-v79 htp-v81 htp-v85 ggml-hexagon
  hearth_whisper_hexagon`（`HEARTH_HTP_ARCHS` 可覆盖列表，默认全部六代）；CMAKE 参数包含
  `GGML_HEXAGON=ON`、`-DPREBUILT_LIB_DIR=android_aarch64`、关闭 OpenMP/OpenCL/
  LLAMAFILE/CURL；主工程与 DSP 子工程分离 CFLAGS（DSP 不能继承 armv8.7a+fp16 主机
  选项）。全部 skel 用同一 prefix-map，重建 v69 与已交付文件字节一致。
- `stage-runtime.py` 校验：pinned llama.cpp revision、NDK revision、arm64 ELF / 全部
  六个 DSP ELF32 `EM_QDSP6`（machine 164）、16 KiB 页对齐、`libhearth_whisper_hexagon.so`
  仅导出 `hearth_whisper_hexagon_api_v1`、禁止 NEEDED `libvulkan.so`/`libOpenCL.so`/
  `libcommon_jni.so`；输出 `common-jni/src/main/jniLibs/arm64-v8a/` 与
  `common-jni/src/main/assets/licenses/whisper-hexagon/runtime-build.json`（含源文件
  SHA-256 快照、`sourceSetSha256`、所有二进制哈希、`htpArchitectures` / `dspSkeletons`
  （每代 skeleton 的大小/SHA-256/arch；`dspSkeleton` 保留 v69 条目）、选择/共存说明），
  并更新 `common-jni/src/main/jniLibs/SHA256SUMS` 与许可文件（whisper.cpp LICENSE、
  llama.cpp LICENSE、FA M1 补丁副本）。
- **部署约束**：DSP skeleton 必须与 `libggml-hexagon.so` 同目录（`htp_lib_dir()` 先看
  `GGML_HEXAGON_LIBHTP_DIR`，再发现模块同目录/`lib`/`../lib` 下是否存在
  `libggml-htp-*`）；APK 以真实文件打包，不能用 `extractNativeLibs=false` 的压缩加载。
  已验证不设环境变量时设备端自动发现同目录 skeleton。
- `scripts/verify-release.py`：ARM64-only 与全量（4 ABI × play/foss）均通过；校验
  APK 签名/版本/ABI/ELF/页对齐/权限、runtime-build.json 源快照与哈希、全部六个 DSP
  ELF skeleton（ELF32 `EM_QDSP6`、hash/大小、无 builder 路径、缺失/多余 arch 拒绝、
  与 `libggml-hexagon.so` 同目录打包）、禁止 Vulkan/OpenCL/JNI 依赖。

## 5. 模型兼容性

- 直接读取 legacy whisper.cpp ggml `.bin`（与用户现有文件一致），通过 `ModelLoader`
  / SHA-256 校验；不生成 GGUF、不写缓存。
- 已验证：
  - `ggml-medium-q5_0.bin`（539,212,467 B，SHA-256 `19fea4b3…3b34220f`）：
    n_vocab 51865、audio 24L/16H/1024、text 24L/16H/1024、n_audio_ctx 1500、
    n_text_ctx 448、np_mels 80；947 tensors；
  - `ggml-large-v3-turbo-q5_0.bin`（574,041,195 B，SHA-256 `39422170…55ffa7e2`）：
    n_vocab 51866、audio 32L/20H/1280、text 4L/20H/1280、n_audio_ctx 1500、n_text_ctx 448、n_mels 128（587 tensors，实测可运行）。
- 支持 F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 权重量化与通用 Whisper 层数
  （tensor 数公式 `11 + 15*n_audio_layer + 24*n_text_layer`，medium=947）；
  不支持的量化类型/形状在加载时明确报错，不静默退化。
- 文本一致性：四 fixture 中 `jfk_trim`、`negation`、`negation_trim` 逐字一致；
  `sample_16k` NPU 为 `years, 22,500`（CPU/POC 同为逗号），Vulkan 为
  `years. 22,500`，均被 `device_report.py` 的允许标点变体接受；turbo 在 `jfk_trim`
  两个后端都额外输出模型自带的 `Thank you.`（非 NPU 差异）。
- 插件限制（与 whisper.cpp C API 的明确差距，均返回错误而非静默）：不支持 VAD、
  `initial_prompt`/`prompt_tokens`、非 greedy 策略、grammar；`audio_ctx > n_audio_ctx`
  拒绝；`suppress_regex` 支持为 regex 匹配（插件实现）。

## 6. 流式短窗质量调查（重要）

### 6.1 现象

生产引擎在 streaming 下用 `chunkDurationMs=200` 会被引擎 clamp 到 4 s
（`promote=4000 ms`、`overlap=1000 ms`、`partialMax=6000 ms`）；4 s 窗对应
`audio_ctx = clamp(windowFrames+16, 224, 1500) = 224`（覆盖 4.48 s 音频）。
设备日志曾观察到 NPU 流式结果出现 `some`（首段 confidence≈0.35）、
`Others call me...`、`I've been here for over a year.`、重复段与时间戳重叠；
Vulkan 在同一次探针中输出更干净。

### 6.2 受控实验（设备 `b01b1c26` + host CPU whisper.cpp 参考）

1. **同一 4 s 窗口（`head4s.wav`）扫描 `audio_ctx`**（`hexbench` 直连同一插件/DSO，
   同 greedy / 同参数）：

| audio_ctx | NPU（ms） | NPU 文本/分段 | Vulkan（ms） | Vulkan 文本/分段 | CPU 参考 |
|---|---|---|---|---|---|
| 224 | 451.6 | `Some call me nature.` / `Others call me...`（2 段 0-256,256-456） | 4090.1 | `Some call me nature. Others call me...`（1 段 0-700） | 同 Vulkan 文本，1 段 0-400 |
| 512 | 634.7 | 2 段 `Some call me nature.` / `Others call me nature.` | 6243.5 | 同 NPU 文本/分段 | 同 NPU 文本/分段 |
| 768 | 826.3 | 同 512 | 8370.7 | 同 | 同 |
| 1500 | 1369.4 | 同 512 | 15659.5 | 同 | 同 |

结论：短窗本身在三个后端都会截断（4 s 内 `Others call me...` 被截），NPU 在 224
只是时间戳/分段更碎；`>=512` 后 NPU/Vulkan/CPU 文本和分段完全一致。

2. **中段 4 s 窗口（从 `sample_16k` 切出 3–7 s、5–9 s、6–10 s，ctx224）**：
   - `mid_3_7`：NPU、Vulkan、CPU **全部**输出
     `Others call me Mother Nature.` / `I've been here for over a year.`
     （同一幻觉！）；`mid_5_9`、`mid_6_10` 三者均输出
     `I've been here for over 4.5 billion years.`。
   - 即 `over a year` 是 Whisper 在 4 s 截断窗口下的模型行为，不是 NPU 或 FP16 引入。
3. **短窗数值**（`HEARTH_WHISPER_HEXAGON_DUMP_LOGITS` 抓首步 logits0，与
   CPU whisper.cpp 参考比对；排除 `-inf` 过滤 token）：
   - ctx224：NPU vs CPU `cos=0.999974`、`relL2=0.0090`、`maxAbs=0.246`，top-1 一致
     （`50364`），top-5 集合 5/5 一致；
   - ctx1500：`cos=0.999986`、`relL2=0.0093`、`maxAbs=0.141`，top-1/5 一致。
   - 结论：**FP16 数值偏差在短窗没有变大**（相对 L2 均约 0.9%），短窗行为由输入截断/
     解码时间戳主导。POC 的 ctx1500 参考（`cos=0.999499` logits、31 token 序列一致）
     继续有效。
4. **whisper.cpp FA padding 假设核对**：CPU 主机 whisper.cpp 在 `flash_attn=false`
   走精确 n_ctx 分支，`flash_attn=true` 走 `GGML_PAD(n_ctx,256)`（224→256）分支；同
   4 s 窗口两边文本/分段相同（ctx224 均 `Some call me nature. Others call me...`），
   logits `cos=0.999681`/`relL2=0.0456`（ctx224）与 `0.999559`/`0.1027`（ctx1500）；
   NPU 与两者均在 0.9995+。因此 padding 不是主因；插件按精确 n_ctx 实现，数值与
   whisper.cpp CPU 参考一致。
5. **引擎流式几何问题**：更新 engine probe 后，在 4 s promote 下 Vulkan 结果同样出现
   重复（`Some call me nature. Others call me... Others call me Mother Nature. ...`）
   且 finalize 段从 `0` 重新计时（未加 `streamedBaseSamples` 偏移）；NPU 因为快
   （10.7 s vs Vulkan 27 s）执行了更多 promote，额外暴露了中段窗口截断段
   `I've been here for over a year.`。这属于 Hearth 既有 streaming worker 的
   promote/finalize 时间轴与去重问题，不是 NPU 插件缺陷。

### 6.3 引擎流式拼装修复（item 98，三个后端共享）

`common-jni/src/main/cpp/whisper/whisper_engine.cpp`：

1. `finalize()` 的尾部段按 `streamedBaseSamples * 1000 / 16000` 偏移到会话时间线
   （不再从 0 重新计时）；
2. promote 与 finalize 尾部走同一个 `commitSegments()`：先 clamp 到产生该段的窗口
   时长，再偏移，再按「与已提交段重叠超过新段时长 50%」去重；<50% 的跨边界内容保留；
3. finalize 开始先清空 `impl_->segments`；buffer 为空时不跑 `runInference`，不会把上次
   batch 残留段序列化进结果；
4. finalize 尾部提交进 `streamedSegments`，消费的尾部样本推进
   `streamedBaseSamples`/`promotedThroughSamples`；finalize 后再 push 同一条时间线
   续用，重复 finalize 幂等；
5. 加固 silence drain：记录 `voicedSamples`/`promotedThroughSamples`，utterance 结束时
   尚未解码的 voiced 音频继续按 promote 窗口冲刷而不是被静默丢弃，同时避免保留的
   overlap 造成无限 promote 循环；
6. 新增日志区分 `Streaming promote: window=... base=... pending=...` /
   `Streaming partial: ...` / `Streaming promote committed: ...` /
   `Streaming finalize committed: ...`，配合原有
   `Streaming geometry: promote=... overlap=... partialMax=...` 和
   `Inference done: N segments, Xms (streaming=1)`。

确定性 host 测试 `common-jni/src/main/cpp/speech/tests/whisper_streaming_test.cpp`
（148 checks）固定假解码段，覆盖偏移、>50% 去重、跨边界不误删、窗口 clamp、空 finalize
清残留、finalize 后继续 push 的偏移，以及 silence flush 不丢 voiced 音频。
`run_speech_tests.sh` 原有 183+43+13 checks 仍全过。

注意：以上只修「拼装」，不改变任一窗口内的 Whisper 解码文本；窗口截断/幻觉仍需靠
窗口/提交策略解决。

### 6.4 2026-12-19 真流式 promote 扫描（修复后）

**旧「8 s promote 重测」误读修正**：8 s 几何下连续语音滚动阈值 =
`promote(8 s) + partialMax(10 s) = 18 s`，超过 `sample_16k.wav` 全长 14.07 s；旧
probe `enableVad=false` 使 `voiceEnded` 永不成立，尾部仅 sleep 400 ms < 900 ms
silenceGrace；`finalize()` 又先停 worker 再整段 batch 解码（`audio_ctx=1500`）。所以
旧结果是一次 14.07 s 整段 batch 解码，**0 次 promote**，不能证明 8 s 窗口安全。

本轮 probe 源码纳入 `scripts/whisper/engine_probe.cpp`（1× 实时：50 ms 帧、每帧
sleep 50 ms；参数 `lang stream_ms vad on|off overlap_ms tail_ms`；Android 上将引擎
log 同步镜像到 stderr）。模型 large-v3-turbo Q5_0（基准）与 medium Q5_0（对照），
NPU（HTP0），音频 `long_64s.wav`（64.772 s）与 `sample_16k.wav`（14.072 s）；黄金文本
用同 probe/同模型/同音频的 batch 输出。判定归一化大小写/标点后 WER，并人工核对
截断/幻觉/重复；`long_64s` 用 `tail_ms=0`（feed 中多次真实 rolling promote，尾部
finalize 为 full-context batch，promote 次数均 >0，全部有效）；`sample_16k` 用
`tail_ms=4000` 以在尾部静默期冲刷出真实 promote（同样全部 >0；最后留下的
`<chunk` 尾窗也是当前引擎真实行为）。长度 >1 的 WER 表示插入/幻觉多于参考词。

**turbo Q5_0 + long_64s.wav（overlap 1 s，VAD on/off 文本逐字相同）**

| chunk | VAD | promotes | partials | 段数 | WER | dist | 时间戳单调 | avg/max promote ms | avg/max partial ms | ELAPSED ms |
|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 4 s | off | 19 | 49 | 28 | 1.104 | 148 | 是 | 353.9 / 910 | 573.4 / 1996 | 66831.7 |
| 4 s | on | 19 | 50 | 28 | 1.104 | 148 | 是 | 351.3 / 910 | 530.4 / 1362 | 66875.6 |
| 5 s | off | 14 | 49 | 25 | 0.701 | 94 | 否 | 472.9 / 973 | 537.7 / 1171 | 66896.2 |
| 5 s | on | 14 | 50 | 25 | 0.701 | 94 | 否 | 467.1 / 930 | 525.1 / 1174 | 67055.5 |
| 6 s | off | 12 | 50 | 14 | 0.254 | 34 | 是 | 450.1 / 530 | 547.6 / 1157 | 67040.2 |
| 6 s | on | 12 | 48 | 14 | 0.254 | 34 | 是 | 443.2 / 510 | 618.1 / 1158 | 67174.4 |
| 7 s | off | 9 | 48 | 19 | 0.269 | 36 | 否 | 539.8 / 732 | 583.5 / 1145 | 66960.0 |
| 7 s | on | 9 | 47 | 19 | 0.269 | 36 | 否 | 521.2 / 581 | 627.0 / 1142 | 67089.8 |
| 8 s | off | 7 | 44 | 16 | 0.224 | 30 | 是 | 527.3 / 602 | 752.0 / 1851 | 67783.3 |
| 8 s | on | 7 | 42 | 16 | 0.224 | 30 | 是 | 533.1 / 624 | 785.3 / 1873 | 67055.5 |

overlap 2 s 变体（turbo long_64s，VAD off，tail_ms=0）：

| chunk | promotes | partials | 段数 | WER | dist | 单调 | avg/max promote ms | ELAPSED ms |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 4 s | 28 | 47 | 33 | 2.201 | 295 | 否 | 451.0 / 1885 | 66884.2 |
| 6 s | 15 | 50 | 21 | 0.299 | 40 | 否 | 473.1 / 559 | 67163.2 |
| 8 s | 9 | 45 | 13 | 0.269 | 36 | 是 | 538.2 / 645 | 66995.6 |

**turbo Q5_0 + sample_16k.wav（overlap 1 s，tail_ms=4000，VAD on/off 文本相同；表中耗时/耗时为 VAD off，VAD on 均在 ±20 ms 内）**

| chunk | promotes | partials | 段数 | WER | dist | 单调 | avg/max promote ms | ELAPSED ms |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 4 s | 5 | 12 | 7 | 1.250 | 30 | 否 | 372.4 / 489 | 19543.5 |
| 5 s | 4 | 12 | 7 | 0.500 | 12 | 否 | 392.2 / 448 | 19553.2 |
| 6 s | 3 | 11 | 3 | 0.292 | 7 | 是 | 474.0 / 563 | 19542.8 |
| 7 s | 3 | 11 | 5 | 0.583 | 14 | 否 | 495.7 / 570 | 19555.5 |
| 8 s | 2 | 11 | 2 | 0.167 | 4 | 是 | 524.5 / 537 | 19574.2 |

**medium Q5_0 对照（long_64s，overlap 1 s，VAD off，tail_ms=0）**

| chunk | promotes | partials | 段数 | WER | dist | 单调 | avg/max promote ms | ELAPSED ms |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 4 s | 19 | 42 | 27 | 0.828 | 111 | 是 | 548.8 / 894 | 67191.5 |
| 8 s | 7 | 34 | 24 | 0.582 | 78 | 否 | 1150.0 / 2874 | 67994.9 |

关键失败样本（均为真 promote 输出，非 finalize 整段）：
- turbo 8 s sample_16k：`... I've been here for over 4.5 years.` / `over 4.5 billion years. ...`
  —— 前一窗在 8 s 处截断产生幻觉，后一窗重叠重解码补出正确句，两段时间重叠
  <50% 被统一去重保留，形成幻觉+重复；
- turbo 8 s long_64s：`And so, And so, ...`、`Do not send the payment today.` 两次、
  第二遍 `Others... Others call me...` 等跨窗重复；
- turbo 4 s：`nature nature nature ...` 长串重复、`over a year`、`22,500 times long`
  反复等严重幻觉（WER>1）；
- medium 8 s：`open the door` 连续 4 段 40 ms 碎片重复、`And so, (beep)` 等，WER 0.582；
- VAD on/off 全部逐字相同：当前 AudioGate（-45 dB、release α=0.25、minSilence
  200 ms）+ 900 ms grace 在 0.9–1.1 s 停顿内未产生 `voiceEnded`（long 日志 0 次 silence
  drain），VAD 只标记 `lastVoiceAt`、不门控缓冲，所以没有改变 promote 时机；
- 4 s 长音频 overlap 2 s 更差（WER 2.201），8 s overlap 2 s 未改善（0.269 vs 0.224）。

### 6.5 结论与待 owner 选型

> 说明：以下为 owner 选型前的历史记录；owner 已选择方案 1 并落地，实测见 §6.6。
> 4–8 s 固定窗口扫描保留作为对照基线。

- **4/5/6/7/8 s 全部失败，不存在实测通过的最小安全窗口**；8 s 是其中最好（turbo
  long WER 0.224 / sample WER 0.167、时间戳单调），但仍有明确幻觉与重复，按判定规则
  算失败；medium 明显更差。原因不是拼装 bug（本轮已修，偏移/去重/clamp 在设备日志与
  JSON 中验证正确），而是 Whisper 在窗口边界截断 + 现有 commit-based promote 会先
  提交截断尾段，重叠窗又无法可靠覆盖已提交错误文本。
- 按 owner 结论规则：**不擅自把窗口加到 >8 s**。`applyStreamingGeometry()` 的
  `max(4000, ...)` 下限本轮保持不变（未落地新的 streaming 窗口值）；在 owner 选型前，
  实时字幕 streaming 仍不是质量可交付状态，batch/离线 NPU 不受影响。
- 备选方案（待 owner 决定后实现）：
  1. **VAD 停顿提交**：在检测到自然停顿（如 ≥300–600 ms 静音，需调整 AudioGate
     release/阈值或直接用更快 release 的 gate）时，仅解码并提交该 utterance；
     优点：fixture 黄金句间有 0.5–0.9 s 停顿，切在句边界可避开大部分截断；缺点：需
     处理 >grace 不语的长句（仍会被窗口切开）、增加 ~0.5 s 提交延迟、VAD 误判风险，
     且当前 AudioGate 实测未能在 0.9–1.1 s 停顿触发 voiceEnded，必须先调参验证。
  2. **两窗一致前缀（LocalAgreement 式）**：滚动重叠窗口解码，只提交连续两窗一致
     的 token 前缀，尾窗仅作 partial 预览；优点：可从机制上避免提交截断尾段幻觉；
     缺点：需要 token/timestamp 对齐与更大 overlap（2–3 s），推理次数与延迟上升，
     会改动 partial/finalize 契约；本轮未实现。
  3. **更大窗口 >8 s**（如 10–15 s，owner 明确批准后再测）：仍不能消除无停顿长句的
     边界截断，需配合 LocalAgreement/VAD；延迟更高。
  4. **社区 whisper.cpp stream 参考**（length 10 s / step 3 s / keep 200 ms /
     audio_ctx 512 + LocalAgreement 风格提交）可作为重构方向，但属于更大改动。
- 已知局限：partial 尾窗仍是截断预览（`getPartial()` 不提交）；跨窗重复若时间戳不
  重叠（如相邻重复句）不在 >50% 去重范围；5 s/7 s 出现新窗首段 startMs 早于上一窗末段
  startMs（重叠窗时间戳非单调，JSON 段按提交顺序）；本轮扫描只在 NPU 跑（Vulkan 慢
  20–50×，wall-clock promote 次数不同，但窗口内文本此前三后端一致），Vulkan/CPU 仅为
  共享同一引擎与修复，未重跑完整矩阵。

### 6.6 方案 1 落地：VAD 停顿提交（item 98 续）

**社区参考与取舍**：whisper.cpp `examples/stream` 用滑动窗口 + token timestamp
推进，`examples/server` 用 `whisper_vad_*`（silero）切分语音，`whisper_streaming`
用 `HypothesisBuffer`/LocalAgreement-n 对重叠窗口做前缀一致提交并把尾窗保留为
partial。本轮按 owner 规则不引入新依赖，直接复用仓库已有能量门控 `AudioGate`
（20 ms 帧、`analyzeFloat` RMS dB）做 endpointing：停顿即整段解码提交；LocalAgreement
需要 token 级对齐/更大重叠且不解决句尾长度，留作 `>60 s` 无停顿长句的后续候选。

**VAD 参数与依据**（20 ms 帧 RMS dB，阈值取 `SttConfig.silenceThresholdDb`，
item 98 默认 -40 dB，item 108 起默认配置 -45 dB + 启动环境底噪标定，安静房有效
阈值 ≈-40 dB，与 item 98 基线对齐，详见下文更新；
`AudioGateConfig` 设 `zeroCrossingMax=1, smoothingAlpha=1,
attackAlpha=1, minActive=minSilence=320`）：

- 实测 `sample_16k.wav`（14.072 s）：-45 dB 下 ≥200 ms 静音间隔仅 5 段
  （0.12/0.3、2.1/0.4、5.22/0.32、5.56/0.36、10.4/0.2 s），400 ms 停顿只切出 2 段；
  -40 dB 下为 (0,0.42)、(2.02,0.92)、(4.98,0.94)、(9.64,0.38)、(10.18,0.52)、
  (13.78,0.28) s，配 400 ms 停顿 + 200 ms pre-roll/post 得 4 个完整句段。-45 dB 会把
  约 -43～-40 dB 的底噪当语音（阈值过低，切不开）；-40/-42/-35 dB 在 `long_64s.wav`
  与 `sample_16k.wav` 均得到约 12 / 4 个干净句段，故选产品默认 -40 dB。
- 停顿阈值 **400 ms**：覆盖 0.5–0.9 s 自然停顿及 0.9–1.1 s 句间间隔；
  20 ms 帧粒度下 0.5 s 留有 1 帧裕量；`whisper_streaming_test.cpp` 验证 300 ms 间隔
  不切分、500/900 ms 均切分。pre-roll 200 ms、post-context 200 ms；停顿检测在
  连续 400 ms 静音后以 `end=voiced+200 ms` 截窗（不把整段静音带入解码）。
- 噪声底噪约 -40 dB 时（`long_64s.wav`）低阈值帧会延长静音计数，本轮通过
  `finalize()` 尾部兜底与 `AudioGate` 帧级判定仍取得 WER 0；更嘈杂环境需调
  `silenceThresholdDb` 或后续换模型 VAD。

**引擎实现**（`whisper_engine.cpp`，仅 `config.enableVad &&
config.audioProcessingMode == AudioProcessingMode::STREAMING` 生效；否则保留固定
窗口/batch 原逻辑）：

- `feedPauseVadLocked()`：逐 20 ms 帧判定；speech 开始时 `openStart =
  frameStart - 200 ms`（夹到 `streamedBaseSamples`），静音连续 ≥400 ms 时把
  `{start, voiced+200 ms}` 放入 `readyUtterances`。
- worker 优先级：ready utterance（整段 `utteranceCommit` 解码，`ProcessingGuard`
  串行）→ 无 open utterance 时只保留 pre-roll+VAD 帧的 silence drain → open 状态下
  每 ≥1 s 新音频、≥700 ms 间隔发布一次 partial 预览（尾窗 ≤6 s、`max_tokens=96`，
  不进入历史）。partial 与 utterance 均走同一 `commitSegments()`（clamp、偏移、
  >50% 重叠去重、追加），提交后清空 `publishedPartial` 并把文本推入 `finalNotices`。
- utterance 解码参数：`no_context=true`、`token_timestamps=false`、`max_tokens=0`、
  `no_speech_thold=config.noSpeechThreshold`、`entropy_thold=2.8`、
  `temperature_inc=0.2`；短窗 `audio_ctx = min(1500, max(512, windowFrames+16))`
  （实测 3 s 窗 `clip_3s` 在 `audio_ctx=224` 让 NPU greedy 触发
  `seek_delta/repetition` 失败，-288 仍失败，≥320 正常；512 对齐 batch 文本并留裕量）；
  >30 s 无停顿 utterance 用 `audio_ctx=0` 全 30 s 保守多窗路径（不截断）。
- NPU greedy-only 运行时无温度回退：utterance 解码若在缩短上下文失败，先**同一后端
  用 `audio_ctx=0` 重试一次**，仍失败才走既有错误/后端回退（不把失败变空成功）。
- 安全上限：无停顿连续语音累计待处理音频超过现有 60 s 队列上限时，push 返回 -1 并
  设置明确错误 `... exceeded 60000 ms without a VAD pause; refusing to truncate audio`，
  不静默截断/幻觉提交；≤60 s 的连续语音在停顿或 finalize 时整段解码（host 测试 31 s）。
- API/生命周期：`IEngine::takeCommittedFinal()` 默认空实现，Whisper pause-commit
  返回并弹出一条已提交文本；`finalize()` pause 分支依次冲刷 ready + open utterance
  （同样入 `finalNotices`，不丢失轮询未取走的提交），空缓冲/全静音不推理、不序列化
  残留段，重复 finalize 幂等，finalize 后再 push 延续同一时间线（base/VAD 状态续用）。
- 日志：`Streaming geometry: ... mode=pause-commit`、`Streaming VAD: threshold=...
  effective=... floor=... margin=... pauseMs=... maxWindowMs=... maxPendingMs=60000`、
  `Streaming pause detected: start=... end=... silence=... queued=...`、
  `Streaming max window reached: start=... end=... queued=... maxWindowMs=...`、
  `Streaming VAD adaptive threshold: floor=... threshold=... config=... frame=...`、
  `Streaming utterance committed: ... accepted=x/y queue_ms=... tail=... final=...`、
  `Streaming finalize committed: windows=... segments=...`。

**item 108 更新（2026-12-21）：最大话语窗口、调参接线与自适应底噪**

- **最大话语窗口（强制提交）**：暂停提交复用已序列化的 `EngineConfig::maxSegmentLengthMs`
  作为强制提交窗口（原生夹到 1000–15000 ms，默认 8000 ms），无停顿连续语音不再
  一直涨到 60 s pending 上限才失败。停顿仍优先：检测到 `>= vadPauseMs`（默认
  400 ms，可由 `vadPauseMs` 配置，原生夹到 100–10000 ms）的停顿按原逻辑在
  `voiced+200 ms` 截窗；若未等到停顿，open utterance 达到 `maxWindowMs` 时在
  当前 20 ms 帧 `frameEnd` 关闭并推入 `readyUtterances`，下一语音帧再按 200 ms
  pre-roll 开新句（允许与上一窗口尾部重叠，由 `commitSegments` >50% 重叠去重与
  `keepFrom` 保持工作；`decodeAndCommitUtterance` 额外保留 200 ms+1 帧 pre-roll，
  防止 worker 先解码时丢掉下一句的 pre-roll）。日志
  `Streaming max window reached: start=.. end=.. queued=.. maxWindowMs=..` 与停顿
  日志可区分。
- **自适应底噪阈值（含真机 QA 回归修正）**：流式默认 `silenceThresholdDb` 由 -40
  改为 -45 dB（`SttTypes.kt` 默认和 `forStreaming()`、`EngineConfig` 默认；
  Cohere/SpeechOptions 保持 -45 不变）。`whisper_engine.cpp` 逐 20 ms 帧算 RMS dB
  标定噪声底噪：启动后的前 25 帧（500 ms）对高于 -70 dB 的环境帧做功率平均，忽略
  数字静音；若语音在标定结束前出现，先停止计入该帧，用此前已积累的 ≥10 帧
  （200 ms）环境均值定标；若环境帧不足 10 帧就遇到语音，则退回保守值
  `config.silenceThresholdDb - 6 dB`（有效阈值即配置值，避免用语音初始化底噪）。
  标定完成时把底噪向上取整到整数 dB，之后再按
  `effective = clamp(max(config.silenceThresholdDb, floor + 6 dB), -50, -25)` 计算
  有效阈值。底噪在 utterance 打开期间及所有高于有效阈值的活动帧上**冻结**，
  不会追踪 -45…-25 dB 的安静语音帧（旧实现 α=0.05 上移会在数秒内把阈值推到 -25 dB
  上限，导致 `sample_16k` 5 段 `*sniff*`、`long_64s` 24 段重复/零长碎片）；只有
  连续 ≥1.5 s 静音（无 open utterance）且该段环境功率均值高于当前 floor + 0.5 dB
  时，才把底噪上抬到该均值的整数 dB，避免持续噪声/音乐环境永久卡在低阈值。安静
  房间（约 -46 dB 底噪）标定 floor=-46 dB、有效阈值 -40 dB，与 item 98 基线窗口
  一致（`sample_16k` 4 段黄金文本、`long_64s` 15 段且 WER 0.000，无 `*sniff*`/
  重复）；≈-40 dB 白噪声标定 floor=-39 dB、有效阈值 -33 dB，400 ms 停顿仍切分
  （`noisy_64s` 19 个停顿窗口）；`noise_20s` 恒定噪声 0 提交；`continuous_70s`
  标定后有效阈值保持 -45 dB，无假停顿，仅 8 个 max-window + 尾窗 = 9 次提交。
  起始帧另有 0.5 dB / 200 ms 双阈值回看：低于 sustain 阈值但 ≥ 有效阈值 - 0.5 dB
  的静音帧若在后续 200 ms 内确认语音，则把窗口起点提前到该帧 pre-roll，补偿软起音
  （`long_64s` 在 8 s 强制窗口下仍为 15 个提交窗口/15 段、WER 0.000、无重复；8 s
  切分后的 `21860–27220` 窗口一次解出 `Ask what... Do not send...`，不再多拆一段）。
  标定结束及标定后有效阈值变化 ≥1 dB 时记录
  `Streaming VAD adaptive threshold: floor=... threshold=... config=... frame=...`
  （校准期间的瞬时均值不刷日志，日志只保留稳定标定值/后续持续变化）。
- **SpeechTuning 接线**：新增 `SpeechTuning.WHISPER_PROFILE_ID = "whisper"`、
  `WHISPER_STANDARD = (8000 ms, 400 ms)` 与 Whisper presets
  `8000/400、2000/400、1200/320`（新增三语 "Standard · 8 s windows" 标签）；
  `SpeechTuningStore.current/fromPreferences/writeInto` 按 profile 默认值处理
  （Whisper 默认存为缺省，不落盘）。`CaptionEngineController.loadEngine()`
  Whisper 分支把 `tuning.maxUtteranceMs` 写入 `SttConfig.maxSegmentLengthMs`、
  `tuning.silenceMs` 写入新增的 `SttConfig.vadPauseMs`（Kotlin 校验 100–10000 ms，
  `parseConfig` 同步校验；`forStreaming()` 默认 8000/-45/400，batch 保持 30000）；
  `CaptionSpeechTimingControls` 在 Whisper 时渲染（profile id `whisper`，测试标签
  `speech-timing-whisper-...`），`CaptionHome` 首页、浮窗设置页与
  `LegacyModelSetup` 管理页均已接入；保存后 `afterSpeechTimingSaved` bump
  `speechSelectionRevision`，沿用 `updateRuntimeConfig` 的 `engineRelevant` 重启
  Whisper；`NpuHtpGuard` 同 owner（WHISPER）重启不触发冲突。
- **60 s 上限保留**：`kMaxPendingSamples` 60 s 检查仍是解码 worker 跟不上/未
  finalize 的真实失败兜底（单次推送 >60 s 或 worker 停滞仍返回原错误且拒绝截断）；
  50 ms 分帧推送的 61+ s 连续语音会按 ≤8 s 强制窗口提交，不再触发 60 s 错误。
- **设备复验待做**：本轮只跑 host native/Kotlin 测试与 QA 构建；NPU turbo Q5_0
  真机 `engine_probe` 复验（连续语音无 60 s 错误且每 ≤8 s 提交、噪声 fixture 停顿
  切分、安静 fixture WER 0、调参 preset 重启后生效）由 coordinator 执行，结果待补。

**Android 接入**（仅实时字幕）：

- `router/stt_jni.cpp` 新增 `nativeTakeCommittedWhisper`；`WhisperEngine.kt` 新增
  `usesPauseCommitFinals` 与 `takeCommittedFinals()`（非阻塞排空提交文本）。
- `CaptionEngineController.kt` 每 100 ms 轮询时先 `takeCommittedFinals()` 逐条
  `promoteFinal()`（exactly-once 进历史/翻译/TTS），partial 仅作显示预览（不再走
  partial 提升逻辑）；`stop()` 在音频队列排空后、drain 等待前调用 `WhisperEngine.
  finalize()` flush 未停顿尾句，由仍存活的 poller 呈现，再由 `stopInternal` 收尾。
  离线/批量路径与其它引擎路径未改。

**真机验证**（`b01b1c26`，NPU HTP0，`engine_probe.cpp` 1× 实时 50 ms 帧；
chunk_ms=200 → 生产 pause-commit；turbo Q5_0；黄金为同模型同音频 batch）：

| `long_64s.wav`（64.772 s，134 词） | promotes | 段数 | WER | dist | 单调 | 重复/幻觉/截断 | ELAPSED ms |
|---|---:|---:|---:|---:|---|---|---:|
| 固定 4 s（§6.4，overlap1/vad off） | 19 | 28 | 1.104 | 148 | 是 | `over a year`、`nature` 长串重复 | 66831.7 |
| 固定 8 s（§6.4，overlap1/vad off） | 7 | 16 | 0.224 | 30 | 是 | `And so, And so`、重复句、`over 4.5 years.` | 67783.3 |
| **暂停提交（本轮，vad on）** | **0** | **15** | **0.000** | **0** | **是** | **无** | **65789.5** |

| `sample_16k.wav`（14.072 s，24 词） | promotes | 段数 | WER | dist | 单调 | 重复/幻觉/截断 | ELAPSED ms |
|---|---:|---:|---:|---:|---|---|---:|
| 固定 4 s（§6.4，overlap1/vad off） | 5 | 7 | 1.250 | 30 | 否 | `over a year`、片段重复 | 19543.5 |
| 固定 8 s（§6.4，overlap1/vad off） | 2 | 2 | 0.167 | 4 | 是 | `over 4.5 years.` 幻觉 + 后窗重解 `4.5 billion years` 重复 | 19574.2 |
| **暂停提交（本轮，vad on，tail4000）** | **0** | **4** | **0.000** | **0** | **是** | **无** | **18721.1** |

停顿提交时序/预览（同一真机日志）：

| 指标 | long_64s | sample_16k |
|---|---:|---:|
| live 停顿提交次数 / 总提交窗口（含 finalize 尾窗） | 13 / 13（finalize windows=0） | 3 / 4（finalize windows=1） |
| 停顿闭合→提交 `queue_ms` avg / max | 591 / 1105 ms | 492 / 512 ms |
| 末次语音→提交出现（400 ms 停顿等待 + `queue_ms`）avg | ≈991 ms | ≈892 ms |
| partial 预览更新次数 / partial 推理次数 | 45 / 46 | 10 / 10 |
| partial 预览更新率 / 中位间隔 | 0.69 /s / 1184 ms | 0.71 /s / 1059 ms |
| partial 单次推理 avg / max | 388 / 1020 ms | 300 / 368 ms |
| 时间戳 | 0→64380 ms 单调，相邻 end≤next start | 0→13700 ms 单调，相邻 end≤next start |

说明：`long_64s` 13 个停顿窗口中 2 个各解出 2 段，合计 15 段；`sample_16k` 3 个
停顿 + finalize 冲刷末句得 4 段。首段从 220 ms 开始（200 ms pre-roll + 20 ms 帧），
末段 `endMs` 不超过音频输入长度。NPU 实测期间无 greedy/重试/后端回退；`clip_3s`
短窗对照（batch 正确 `And so, my fellow Americans,`）在 `audio_ctx=224/288` 时 NPU
失败，`320/352/384/512/768/1024/1500` 均正确，其中 512 推理约 448–463 ms，1500
约 1365–1404 ms。

**测试与构建**：

- `common-jni/src/main/cpp/speech/tests/whisper_streaming_test.cpp` 扩展为 **355
  checks PASS**：除原 12 个拼装场景外，新增 pause-commit 的 400 ms 边界（300 ms
  不切/500/900 ms 切）、200 ms pre-roll/post-context、窗口 clamp/基准偏移/去重、
  partial 预览清除、静音/底噪零推理且不序列化残留、31 s 无停顿整段 `audio_ctx=0`、
  60 s 上限显式失败、finalize tail 入队恰好一次、finalize 后续 push 时间线续用、
  缩短上下文失败后一次 full-context 重试。
- `bash common-jni/src/main/cpp/speech/tests/run_speech_tests.sh` 全过：
  `speech_test 142`、`phonon_backend_test 73`、`whisper_failure_test 183`、
  `whisper_streaming_test 355`、`transcribepsy_backend_test 43`、
  `transcribepsy_gpu_test 13`。
- Gradle：`:common-jni:compileDebugKotlin :app:compileFossDebugKotlin` 通过；
  `:common-jni:testDebugUnitTest :app:testFossDebugUnitTest --tests
  'com.sal7one.transiber.caption.*'` 通过（`BUILD SUCCESSFUL`）；
  `:common-jni:externalNativeBuildDebug -x verifyAndroidAbiConfiguration` 通过（4 ABI
  原生库重编；该 verify 任务单独调用要求先有 app finalized ABI model）。

**局限与已知问题**：

- 400 ms 停顿会把长句内的停顿当句边界：`long_64s` 中 `And so my fellow Americans,`
  与随后 `Ask not...` 分成两段（下一句首字母大写），归一化 WER 仍 0；若需要更少切分
  可调高停顿但会牺牲 0.5 s 停顿触发。自适应底噪（默认配置 -45 dB，启动环境标定
  floor 向上取整 + 6 dB，夹 -50..-25 dB，utterance 期间冻结，仅 ≥1.5 s 持续静音
  可上抬）在 background music/≈-40 dB 噪声下会按环境抬高有效阈值，但强噪声
  （>-25 dB）仍可能与语音混淆；若环境噪声在说话前不足 200 ms 就出现语音，会退回
  保守的 -51 dB 底噪（有效阈值 -45 dB），此时噪声停顿可能切不开，只能依赖 8 s
  最大窗口；阈值上限 -25 dB 意味着持续语音/强噪声的区分仍依赖能量 VAD 的固有
  局限。真机噪声/安静 fixture 复验待 coordinator 执行。
- 连续无停顿长句不再依赖 60 s 显式失败：达到 maxWindowMs（默认 8 s，1–15 s 可调）
  会在 `frameEnd` 强制提交并带 200 ms 重叠 pre-roll；12 s 以上长句被切成多个窗口，
  跨窗 >50% 重叠段去重仍沿用 `commitSegments`，但窗口边界可能切断句子/标点。
  `kMaxPendingSamples` 60 s 仅作为解码 worker 停滞/单次推送过长的失败兜底；真正的
  LocalAgreement 前缀一致提交仍未实现。
- 仅 turbo Q5_0 真机重跑过旧停顿提交（medium、Vulkan、CPU 控制组与该轮 item 108
  的 8 s 窗口/自适应阈值/调参均未上机）；本轮未重建/安装 APK，UI 层仅通过 Kotlin
  单测验证，设备端 `engine_probe` 复验待 coordinator 执行。
- `audio_ctx` min512 + 失败重试会增加短句编码开销（实测每个 utterance 约 0.4–1.1 s
  提交延迟，含排队；长窗 13 s 约 0.9 s）；partial 仍是尾窗截断预览（≤6 s/96 token，
  仅显示，不提交）。

## 7. 验证记录（本机/设备）

设备：`b01b1c26`（`23013RK75C`，Android 15，arm64-v8a），截至于 2026-12-19。
每次设备运行均通过 `timeout` + `flock /tmp/hearth-phone.lock`（锁内仅执行 adb
客户端，避免 adb server 继承锁 fd）。

### 7.1 产品引擎 batch 矩阵（`engine_probe`，NPU/Vulkan 同模型同 fixture）

duration：sample_16k 14.072 s，jfk_trim 10.956 s，negation 7.371 s，negation_trim 7.358 s。

| 模型 | fixture | NPU elapsed (ms) | NPU 文本 | Vulkan elapsed (ms) | Vulkan 文本 | 速度比 |
|---|---|---:|---|---:|---|---:|
| medium | sample_16k | 2141.3 | `Some... years, 22,500...`（标点变体） | 17123.8 | `Some... years. 22,500...`（黄金） | 8.00× |
| medium | jfk_trim | 1912.4 | 黄金（2 段） | 16676.0 | 黄金（2 段） | 8.72× |
| medium | negation | 1940.6 | 黄金 | 16510.3 | 黄金 | 8.51× |
| medium | negation_trim | 1910.5 | 黄金 | 16643.0 | 黄金 | 8.71× |
| large-v3-turbo | sample_16k | 1570.6 | 黄金标点变体（单段） | 27603.6 | 黄金（单段） | 17.58× |
| large-v3-turbo | jfk_trim | 1554.4 | 黄金 + `Thank you.`（2 段） | 27765.5 | 黄金 + `Thank you.`（2 段） | 17.86× |
| large-v3-turbo | negation | 1540.1 | 黄金 | 27557.1 | 黄金 | 17.89× |
| large-v3-turbo | negation_trim | 1545.7 | 黄金 | 27614.6 | 黄金 | 17.86× |

对应 RTF（elapsed/audio）：medium NPU 0.152–0.263；medium Vulkan 1.22–2.26；
turbo NPU 0.112–0.210；turbo Vulkan 1.96–3.75。加载时间：medium NPU 4.55–4.89 s /
Vulkan 4.68–4.83 s；turbo NPU 4.78–5.20 s / Vulkan 4.27–4.57 s。

### 7.2 多窗、语言与回退

- `long_64s.wav`（64.772 s = 2×(sample_16k+jfk_trim+negation_trim)）：NPU
  `ELAPSED_MS=9812.6`，18 段，时间戳 0..65000 ms，文本完整正确（30 s 窗口 + 跨窗
  无丢段）；`processingTimeMs=9810`。
- `language=auto`（NPU medium sample）：`language=en`，`ELAPSED_MS=3015.4`
  （检测额外 0.87 s），文本/分段与固定 en 一致。
- 自动回退（当前 staged 库、当前引擎）：
  - 工作目录仅含 `libhearth_whisper_vulkan.so`（无 hexagon 插件），`auto` →
    `INIT_MS=4848.3`、`RUNTIME=Vulkan GPU: Adreno (TM) 730 + CPU`、
    `ELAPSED_MS=17135.2`，黄金文本；
  - 目录含插件和依赖但缺对应 `libggml-htp-v<arch>.so`，`auto` → 日志
    `HTP0 failed to open session ... error 0x80000406`，随后
    `RUNTIME=Vulkan ...`、`ELAPSED_MS=17220.8`，黄金文本；
  - 同一目录强制 `npu` → `INIT=failed INIT_MS=62.2 RUNTIME=`，
    `ERR=ggml-hex: failed to open session (see log for details)`（显式失败，不静默）。
- 强制开关：`setprop debug.hearth.whisper_acceleration force-vulkan` + `auto` →
  Vulkan（17345.2 ms）；`force-npu` + 配置 `vulkan` → NPU（2158.5 ms）；随后属性
  已清空（`getprop` 为空）。
- 无环境变量时 HTP skeleton 自动发现：`cd D && LD_LIBRARY_PATH=.`（不设
  `GGML_HEXAGON_LIBHTP_DIR`）→ `INIT=ok`、session URI
  `file:////data/local/tmp/hearth-r6-npu-whisper/libggml-htp-v69.so`、NPU 2155.4 ms。
- host 侧伪插件验证推理期回退（`/tmp/fake-whisper-plugins`，真实
  `whisper_engine.cpp`）：NPU 插件 `whisper_full` 返回 -77 → 日志
  `Whisper Hexagon NPU unavailable or failed (whisper_full (pass#1) failed: -77); falling back`
  → 加载 Fake Vulkan → `RESULT` 为 Vulkan 文本；证明推理失败回退路径。

### 7.3 主机测试与构建产物

- `bash common-jni/src/main/cpp/speech/tests/run_speech_tests.sh`（item 98 续）：
  `speech_test: 142 checks PASS`、`phonon_backend_test: 73 checks PASS`、
  `whisper_failure_test: 183 checks PASS`、`whisper_streaming_test: 355 checks PASS`、
  `transcribepsy_backend_test: 43 checks PASS`、`transcribepsy_gpu_test: 13 checks PASS`
  （包含 AUTO 回退、force-Vulkan/force-NPU/force-CPU、parse `auto/npu/bogus`、
  audio_ctx 传递、streaming reset、finalize 偏移/统一去重/clamp/续用，以及
  pause-commit 全部新增场景，见 §6.6）。
- Gradle（item 98 续）：`:common-jni:compileDebugKotlin :app:compileFossDebugKotlin`
  与 `:common-jni:testDebugUnitTest :app:testFossDebugUnitTest --tests
  'com.sal7one.transiber.caption.*'` 通过；`:common-jni:externalNativeBuildDebug -x
  verifyAndroidAbiConfiguration` 4 ABI 原生库编译通过。设备验证使用 1× 实时
  `engine_probe`（NPU HTP0，turbo Q5_0，pause-commit）复跑 `long_64s`、`sample_16k`，
  结果见 §6.6。
- 设备流式扫描（item 98，b01b1c26 NPU）：`long_64s.wav` + `sample_16k.wav`，turbo/
  medium Q5_0，overlap 1 s 全矩阵 chunk 4–8 s × VAD on/off，overlap 2 s 抽查
  turbo long_64s 的 4/6/8 s，`scripts/whisper/engine_probe.cpp` 1× 实时输入；
  promote 次数均 >0，结果见 §6.4；所有窗口组合均未通过黄金文本判定。
- Gradle：`./gradlew test` 最终复跑 **BUILD SUCCESSFUL in 7m 30s**（此前一次
  遇到的 `TranslatorChooserRefreshTest` Robolectric 时序 flake 单类重跑通过；
  `WhisperAccelerationTest`、`BenchmarkExecutionMetadataTest` 通过）。
- QA APK（arm64，`-PhearthAbis=arm64-v8a`）：
  - play QA：128,494,347 bytes，SHA-256 `afa7d905…e3a5a6b21`；
  - foss QA：117,725,545 bytes，SHA-256 `7c632d47…9f353bda`；
  - `python3 scripts/verify-release.py --arm64-only` PASS；最终源码集全量
    `verify-release.py`（4 ABI × play/foss、universal，共 10 个 QA APK）PASS。
  - 设备安装：`adb install -r app-play-arm64-v8a-qa.apk` → `Success`；
    `pm list packages` 显示 `com.sal7one.transiber.qa`，`versionName=0.30.5`、
    `versionCode=123`；`am start` MainActivity 冷启 358 ms、topResumedActivity
    正常。APK 内包含 6 个 Hexagon/GGML 库与 licenses/runtime-build.json（由
    verify-release 校验）。
- 说明：QA APK 的完整 UI E2E（应用内导入 539 MB 本地模型并通过界面触发转写）未由
  adb 脚本驱动（QA 构建非 debuggable，`filesDir` 不可写；设备无网络且 app 首次启动
  无模型）；所有引擎/NPU/回退路径已用与 APK 同一编译产物的 `engine_probe` 及
  真实 staged 库在设备上验证。若需 UI 冒烟，需要 owner 在设备上手动导入模型或
  在可调试构建上跑。

## 8. 已知限制与风险

1. **流式策略（重要）**：固定 4–8 s 真 promote 扫描仍全部失败（§6.4）；owner 已选
   VAD 停顿提交并落地（§6.6），`enableVad && STREAMING` 时默认启用，NPU turbo 两个
   fixture 实测 WER 0、无重复/幻觉/截断、时间戳单调。item 108 起：最大话语窗口复用
   `maxSegmentLengthMs`（默认 8 s，夹 1–15 s）强制提交；流式默认阈值改为 -45 dB +
   启动环境标定底噪（floor 向上取整 +6 dB，夹 -50..-25 dB，utterance 期间冻结），
   400 ms 停顿默认不变；SpeechTuning 的
   Whisper profile（8000/400 默认，2000/400、1200/320 presets）经
   `maxSegmentLengthMs`/`vadPauseMs` 接到 native，UI 可调；60 s 队列上限仅保留为
   worker 停滞/单次推送过长兜底。剩余风险：能量 VAD 阈值在强噪声下仍依赖启动环境
   标定与持续静音上抬（>-25 dB 会与语音混淆，环境噪声不足 200 ms 就出现语音时退回
   保守阈值）；400 ms 停顿可能切分长句内停顿（标点/大小写变化）；
   LocalAgreement 未实现；停顿提交延迟约 0.9–1.0 s（400 ms 停顿 + ~0.5 s NPU 解码，
   长窗 max ~1.5 s），partial 仍是 ≤6 s 尾窗预览；NPU greedy-only 需 utterance
   `audio_ctx≥512` 且失败时 full-context 重试；medium/Vulkan/CPU 未重跑 pause-commit；
   item 108 的设备端 NPU 复验待 coordinator 执行（未上机前不要把 host 测试当作设备
   结论）。batch/离线 NPU 不受影响；固定窗口旧路径保留在 `enableVad=false` 回退使用。
   不要把旧短窗结果当作 NPU 数值缺陷。
2. **原生库体积**：NPU 运行时共约 15 MB（5 个 Android SO + 6 个 DSP skeleton），
   其中 v69 skeleton 1.75 MB、v73/v75/v79/v81/v85 各约 2.0–2.1 MB（合计约 12.1 MB）；
   所有 `libggml-htp-v*.so` 都是 ELF32 DSP 文件，绝不能交给 Android linker 链接。
3. **共存**：Vulkan DSO 静态链接 ggml 0.9.2，Hexagon 使用 ggml 1.2；二者只靠
   `RTLD_LOCAL` + 隐藏符号 + 不同 SONAME（`libggml.so` 等仅属于 Hexagon 侧）共存；
   不可把 Hexagon 的 `libggml*.so` 作为 Vulkan DSO 的 NEEDED，也不要 `dlclose`。
4. **模型覆盖**：设备实测仅 medium-q5_0、large-v3-turbo-q5_0；其他量化/架构
   （如 small/base/tiny、q5_1/q8_0）走同一通用加载/图构建逻辑，但未逐一上机。
5. **插件 API 限制**：插件本身无 VAD/prompt/beam/grammar 支持（流式 VAD 停顿由
   `whisper_engine.cpp` 侧能量帧实现）；`initial_prompt` 会明确失败；非 greedy 策略
   不支持；语言自动检测可用（独立首步）。
6. **UI 默认语义**：`SpeechAccelerationStore` 仍显示 cpu/vulkan；默认 `cpu` 现在
   映射到 `AUTO`，因此默认自动启用 NPU/Vulkan 回退；强制 CPU 只能通过测试开关或
   配置层，若产品要求 UI 显式“CPU 强制”需后续在设置页增加 `auto/npu` 选项。
   `engineLabel` 在运行时从 NPU 回退到 Vulkan 后仍按加载时文本显示（下一次加载
   刷新）。
7. **性能数据口径**：设备 elapsed 为单次 `transcribeBatch`（含 mel/图执行/CPU
   投影，不含模型加载）；不同日/温度/后台会有波动；host CPU whisper.cpp 仅作
   数值参考，不作为性能基线。
8. **Whisper Hexagon NPU 与 Cohere NPU 共用一套 ggml-hexagon**：二者现在链接同一组
   共享 `libggml*.so`（由 llama.cpp `fe27d4cb` 统一构建，合并 transcribe 兼容补丁、
   HTP prefix-map 补丁、FA M1 HVX 补丁与 HTP session 释放补丁），进程内只有一个
   ggml-hexagon 注册表和一个 HTP0 会话；Cohere NPU 的 `libhearth_transcribe_cpp_npu.so`
   不再静态编译 ggml，而是 NEEDED 同一套 `libggml.so` / `libggml-base.so` /
   `libggml-cpu.so` / `libggml-hexagon.so`，两边引用同一组 `libggml-htp-v<arch>.so`
   DSP skeletons。共享的 HTP0 会话（含 8 MB VTCM）在第一次创建 HTP backend 时建立并保持到
   进程结束，之后的 Whisper/Cohere 引擎（同模型重启、语言切换、跨模型切换）直接复用，
   不在引擎销毁时释放。`0002-hexagon-release-session.patch` 提供的
   `ggml_backend_hexagon_release_session()` API 仍保留在运行时构建中，但
   `whisper_hexagon_plugin.cpp` 的 `destroyContext` 与 `transcribe_cpp_backend.cpp`
   的 `resetBackend`/`~Recognizer` 故意不调用它：在 Redmi K60 的 app 路径上，释放旧
   会话后 vendor fastrpc 内核仍能看到该 app tgid 的旧 `fastrpc_file`，下一次 open 会
   以 `apps_dev_init failed for domain 3, errno File exists` /
   `ggml-hex: failed to open session` 失败（item 111）。因此不要把释放调用重新加回
   引擎销毁路径。剩余限制：VTCM/HTP 在 Hearth 运行期间由本进程独占持有（与统一前
   行为相同），其他 app 同时初始化可能报 `0x80000402`（AEE_ENOMEMORY），完全关闭
   Hearth 后释放。app 层 `NpuHtpGuard` 在引擎释放（正常停止、暂停、shutdown、取消加载）
   时清除归属，顺序切换 Whisper NPU ↔ Cohere NPU 不再被拦截；仅在真正并发重叠加载
   时给出可操作错误。另注意 `whisper_hexagon_plugin.cpp` 在
   `describeDeviceInternal()` / 初始化时设置的 `GGML_HEXAGON_FA_M1_HVX=1` 现在作用于
   共享注册表（`setenv(..., 0)` 不覆盖已有值），Cohere 后续会话也会继承该环境变量，
   需在真机测量 Cohere 输出与性能。

## 9. 相关文件

- 运行时：`common-jni/src/main/cpp/whisper/hexagon/{whisper_hexagon_plugin.cpp,
  CMakeLists.txt,exports.map}`；staged libs：`common-jni/src/main/jniLibs/arm64-v8a/`。
- 产品集成：`common-jni/src/main/cpp/whisper/{whisper_runtime.h,whisper_engine.cpp}`、
  `common-jni/src/main/cpp/common/{engine_interface.h,engine_interface.cpp}`、
  `common-jni/src/main/cpp/router/stt_jni.cpp`、
  `common-jni/src/main/cpp/whisper/tests/whisper_failure_test.cpp`、
  `common-jni/src/main/cpp/speech/tests/whisper_streaming_test.cpp`、
  `scripts/whisper/{hexagon/*,engine_probe.cpp}`、`scripts/verify-release.py`。
- Kotlin：`common-jni/.../engine/whisper/WhisperEngine.kt`、`model/SttTypes.kt`、
  `app/.../caption/{CaptionEngineController.kt,...}`、
  `app/.../benchmark/{LocalBenchmarkRunner.kt,BenchmarkExecutionMetadata.kt,BenchmarkResultsTable.kt}`。
- 记录：`docs/npu-gguf/poc/REPORT.md`（POC 基准/数值/31-token 一致性）、
  `docs/npu-gguf/REPORT.md`（工具链/设备探索记录）。
