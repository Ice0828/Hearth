# 设备 / 主机 / 社区盘点（2026-12-19）

## 设备 b01b1c26（Redmi K60 / 23013RK75C / SM8475 / taro / Android 15 / SDK 35）

原始命令输出见 `docs/npu-spike/notes/device-*.txt`（由 `scripts/inventory_device.sh` 生成）。

- SoC：`ro.soc.model=SM8475`，`ro.board.platform=taro`，`ro.hardware=qcom`，HTP 代际 v69（
  `/vendor/lib64/libSnpeHtpV69Stub.so`、`/vendor/lib/rfsa/adsp/libSnpeHtpV69Skel.so`）。
- `/vendor/lib64` 相关库：
  - `libSNPE.so` 10,517,696 B（world-readable，`same_process_hal_file`，在 `/vendor/etc/public.libraries.txt`）
  - `libSnpeHtpV69Stub.so` 358,232 B、`libSnpeHtpV68Stub.so` 358,232 B、`libSnpeHtpPrepare.so` 16,135,928 B
  - `libQnnHtpAltPrepV69Stub.so` 存在但 shell 无读权限（`ls: Permission denied`，SELinux/权限限制）
  - `libOpenCL.so` 163,264 B、`libcdsprpc.so` 413,552 B、`libadsprpc.so` 413,560 B、
    `libsnpe_dsp_domains_v2/v3.so`
- `/vendor/lib/rfsa/adsp`：`libSnpeHtpV68Skel.so` 5,201,100 B、`libSnpeHtpV69Skel.so` 6,394,984 B；
  `libQnnHtpAltPrepV69Skel.so` 存在但没有读权限；无 `libQnnHtpV69Skel.so`。
- `/vendor/lib64` 无 `libQnnHtp.so`、`libQnnSystem.so`、`libQnnHtpV69Stub.so`（只有 `libSnpe*` 和不可读的
  `libQnnHtpAltPrepV69Stub.so`）；`/vendor/etc` 下无 HTP 配置文件（grep 为空）。
- `libSNPE.so` 盘点：
  - `nm -D libSNPE.so | grep -i qnn` **无导出** `QnnInterface_getProviders` / `QnnSystemInterface_getProviders`；
    导出的是 C++ `zdl::SNPE::*`（669 个动态符号）。`strings` 里有 `QNN API Version: 1.12.0`、
    `QnnContext_createFromBinary`、`lib/QnnHtpSkel.so`、`file:///libQnnHtpV69SkelInternal.so?snpe_skel_handle_invoke...`
    等 SNPE 2.x/QNN 内部实现字符串，以及 `libQnnHtpV69SkelInternal.so` 引用。
  - `libSnpeHtpV69Stub.so` 引用 `libcdsprpc.so`、`libSnpeHtpV69Stub.so`，FastRPC skel URI：
    `file:///libQnnHtpV69Skel.so?snpe_skel_handle_invoke...&_dom=cdsp`，并带
    `hexagon-sdk-4.3.0_v69` 路径字符串。
  - 结论：系统 `libSNPE.so` 不是 QNN EP 可直接 `dlopen` 的 `libQnnHtp.so`（没有 `QnnInterface_getProviders`
    导出），不能直接替换 QNN runtime；需要自带 `libQnnHtp.so`（Maven `qnn-runtime` AAR 提供了）。
- Android linker namespace：`/vendor/etc/public.libraries.txt` 含 `libSNPE.so`、`libadsprpc.so`、
  `libcdsprpc.so`、`libsdsprpc.so`、`libOpenCL.so`；app 需在 manifest 声明
  `<uses-native-library android:name="libcdsprpc.so" .../>`（社区 whisper-htp-android README 指出的
  关键坑）。shell 域不是 namespace-restricted：交叉编译的 `dlopen_probe` 成功 dlopen
  `libSNPE.so`、`libSnpeHtpV69Stub.so`、`libOpenCL.so`、`libcdsprpc.so`、`libadsprpc.so`、
  `libSnpeHtpPrepare.so`；`libQnnHtpAltPrepV69Stub.so` 因无读权限失败（`dlopen failed: library ... not found`）。
- 设备空闲空间：`/data` 168 GB 可用；推送 335 MB 模型 7.8 s（~41 MB/s），推送 43 MB 库 <1 s。

## 主机（Linux x86_64）

- 无现成 Qualcomm SDK：`ls ~/Downloads ~/opt ~/.local/opt /opt | grep -i -E 'qairt|snpe|qnn|qualcomm|ai.hub'`
  无匹配；`find /home/cww -maxdepth 4 -iname '*qairt*' -o -iname '*snpe*' -o -iname '*qnn*'` 只命中本 spike 的下载目录。
- Python：`/usr/bin/python3` 有 numpy，无 torch/onnx/onnxruntime/optimum/transformers/huggingface_hub/qai_hub；
  `/home/cww/miniforge3/bin/python3` 有 pip 26.2.1，但同样无上述包。未安装任何包（走预编译产物不需要）。
- QAIRT / QNN SDK 下载（不经登录）：
  - 官方文档 `docs.qualcomm.com/doc/80-70029-15B/topic/qairt-install.html` 的 **Direct Download** 链接
    “No prerequisites for download”：
    `https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.43.0.260128/v2.43.0.260128.zip`
    → GET Range `0-0` 返回 **HTTP 206**，`content-range: bytes 0-0/1545361255`（1.44 GB），前 1 KB 是 `PK\x03\x04` zip 头；
    说明 **无需登录即可下载**（注意：对同一 URL 用 HEAD 会 403；用 GET Range 才 206）。
  - 猜测的 2.53.40 直链（`/All/2.53.40.260929/v2.53.40.260929.zip`）返回 404（文档只列了 2.43.0 直链）。
  - 本机是 Arch Linux，不是官方要求的 Ubuntu 22.04；本 spike 未安装/运行 QAIRT SDK converter（预编译包已满足需求）。
  - PyPI `qairt`：404；`qai-hub` / `qai-hub-models` 有包（qai-hub 0.61.0），但提交 Workbench 编译/Profile 任务需要
    Qualcomm ID + API token（官方 model card 写明 “Sign up … to run these models on a hosted Qualcomm device”）。
  - 环境变量无 `QAI_HUB_API_TOKEN`；未注册账号（未使用 Workbench，改用公开预编译资产）。
- Maven Central 公开可用（无需登录）：
  - `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.27.0`（AAR 含 `libonnxruntime.so` 21,105,856 B，已内建 QNN EP；
    `ORT_API_VERSION=27`，AAR 自带 headers）
  - `com.qualcomm.qti:qnn-runtime:2.51.0`（AAR 含 `libQnnHtp.so` 4,158,496 B、`libQnnHtpV69Stub.so` 795,440 B、
    `libQnnHtpV69Skel.so` 13,180,108 B、`libQnnSystem.so` 4,125,504 B、`libQnnHtpPrepare.so` 88,106,984 B 等）
  - 2.53.0 也存在（更大，含 V68–V85），但我们选 2.51.0 与模型 QAIRT 2.51.0 精确匹配。
- 下载通道：单连接 S3 大文件会 10 MB 左右 TLS EOF/限速，用 8–12 并发 4 MB Range 下载稳定
  （脚本 `/tmp/hearth-npu/pdl.py`，见报告）。

## 社区与官方资产盘点

- **thedevguy/whisper-htp-android**（MIT）：Android app，Whisper Large-V3-Turbo fp16 / Small-Quantized w8a16，
  ORT Android QNN EP + AI Hub 预编译 context binary + 固定形状 200-token KV-cache decode（右对齐、self-KV 原样回灌、
  原始 logits argmax），自带 log-mel 前端与 detokenizer。本 spike 的 CLI 就是复用其 C++ 核心改写成 shell 可执行文件
  （见 `scripts/npu_whisper_cli.cpp` 头部注释）。关键经验：manifest 声明 `uses-native-library libcdsprpc.so`；
  `ADSP_LIBRARY_PATH` 指向含 `libQnnHtpV69Skel.so` 的目录；用 `high_performance` 而非 `burst`（散热）。
- **Qualcomm AI Hub 公开预编译资产**（v0.69.0，2026-11-29 构建，无需登录即可下载）：
  - `qualcomm/Whisper-Small-Quantized`：`precompiled_qnn_onnx` w8a16，含 `qualcomm-snapdragon-8gen1`
    （SM8450/SM8475，HTP v69），QAIRT 2.51.0，ORT 1.30.0，zip 285,206,900 B（encoder.bin 111,915,008 B +
    decoder.bin 223,563,776 B + 两个 ONNX EPContext 包装 + metadata.json）。
  - `qualcomm/Whisper-Medium-Quantized`：同样有 `qualcomm-snapdragon-8gen1` precompiled_qnn_onnx w8a16
    （zip 771,837,904 B），QAIRT 2.51.0，ORT 1.30.0；正在实测（见正文）。
  - `qualcomm/Whisper-Large-V3-Turbo-Quantized`、`qualcomm/Whisper-Small`（float）也有 8gen1 包。
  - AI Hub 支持 `qualcomm-snapdragon-8gen1`（v69）目标并发布了预编译包，因此不需要 Workbench 账号也能拿到
    Small/Medium/Turbo 的 v69 context binary；但 **自定义模型/自定义量化** 仍需要账号 + token（或本地 QAIRT SDK）。
- **BricksDisplay/whisper-small-qnn**（HF，Apache-2.0）：把 AI Hub v0.67.0 的 precompiled QNN ONNX repack 给
  transformers.js/ORT QNN EP，说明 ORT >=1.24.1 + QAIRT 2.51 可用；包含 per-chip（含 snapdragon-8gen1）目录与
  `static_io` 元数据（uint16 输入/logits、uint8 KV、200 窗口）。
- **hohmannc1/whisper-large-v3-turbo-qnn-android**（HF）：同一路线（ORT QNN EP + `*_qairt_context.bin`）的
  sm8450/sm8550/sm8650/sm8750/sm8850 包，README 明确指出需自带 QNN runtime（不能 redistrib 单独提供）。
- **coffeecatai/qnn-encoders**（HF）：只有 encoder 的 qnn-v69 fp16（small/turbo/qwen3-asr 等），无 decoder；
  本研究没走这条路，但可作为 encoder-only 备选。
- **ONNX Runtime QNN EP 文档**（onnxruntime-qnn `QNN-ExecutionProvider.md`）：Maven 插件 EP 坐标
  `com.qualcomm.qti:onnxruntime-android-qnn:2.9.0` + ORT 1.30.0 + qnn-runtime 2.53.0；我们使用的是
  Microsoft 内置 QNN EP 的 `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.27.0`，与社区样本一致。
