# r5-npu-gguf：NPU 通用 GGUF 运行时评估（llama.cpp Hexagon v69 → whisper.cpp，item 95）

- 工作树：`/home/cww/orca/workspaces/Hearth/hearth-r5-npu-gguf`（分支 `Ice0828/hearth-r5-npu-gguf`，基线 `0168d9b`）
- 设备：`b01b1c26`（Redmi K60 / SM8475 / HTP v69 / Android 15 / SDK 35）
- 大文件目录（不入 git）：`/home/cww/Downloads/npu-gguf/`（完成后已清理，见 §8）
- 状态：**完成**（2026-12-19）

---

## 预测（动手前，2026-12-19 02:10）

**A. 工具链可行性 —— 预计可行（偏乐观），主因是本机有 `bwrap`/`unshare`/`chroot` 且无需 qemu**

- 已经确认（盘点阶段）：本机没有 docker/podman/nerdctl/buildah/skopeo/crane/umoci/proot，
  `sudo -n` 需要密码不可用；但 **`bwrap 0.13.1`、`unshare`、`chroot`、`qemu-aarch64 11.1.4` 都在**，
  Android SDK 已有 NDK `27.0.12077973`（非 r28b），无 Hexagon SDK / OpenCL SDK。
- `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` 的 OCI index 含 **`linux/amd64`** manifest
  （另加一个 attestation manifest）；amd64 镜像共 11 层、压缩总计 **2,455,368,382 B（≈2.45 GB）**，
  最大两层 1.166 GB / 803 MB。→ 不需要 qemu-user；直接匿名 token 拉 blob、解层到
  `~/Downloads/npu-gguf/rootfs`，用 `bwrap` 绑定 host 目录后在本机 native 跑 x86_64 的
  Hexagon SDK / NDK 交叉工具链（或直接把 `/opt/android-ndk-r28b`、`/opt/hexagon/6.7.0.0`
  路径指给 CMake 原生构建）。**预计 A 能通，耗时 ~20–40 分钟（下载+解层+CMake 构建）。**
- 若层内路径与文档预期不符（例如 Hexagon SDK 缺 hexagon-clang 许可证/需登录），则退路：用
  Qualcomm 公开直链/NDK r28b 直下，或记录精确阻塞证据（每层文件面、缺的工具、错误）。
- 预计产物：`libggml-hexagon.so`（arm64）、`libggml-htp-v69.so`（DSP skel，需 PR #34082 分支）
  、`llama-bench` / `llama-cli` / `test-backend-ops`；`GGML_OPENCL=OFF`（不必带 OpenCL SDK；
  preset 里 OPENCL_SDK_ROOT 可让 CMake 忽略或加 `-DGGML_OPENCL=OFF`）。
- PR #34082 现状：仍 **open**（未合并），head `fe27d4c`（2026-12-15），base `3f4c934`；
  +837/−121，27 文件，14 commits。mainline release 已发布 `llama-*-bin-android-arm64-snapdragon.tar.gz`
  （只有 v73/v75/v79/v81，无 v69）→ 必须自建 PR 分支或找第三方 v69 预编译（未证实存在，预计没有）。

**B. 真机验证（SM8475 / HTP v69）——预计能跑通，但 v69 是 FP16 HMX 新路径，风险中等**

- 预计 `HTP0` session 能打开（`libggml-htp-v69.so` 经 FastRPC/cdsp 加载），`test-backend-ops`
  MUL_MAT / FLASH_ATTN_EXT 大比例通过（作者在 SM8450 上报告 MUL_MAT 2173/2173、FA 3562/3563；
  SM8475 同 arch，但**未经实测**，预计 90%+ 通过，可能有 1–2 个 FA mask/布局 case 失败或回 CPU）。
- 预计 `llama-bench` 速度（Qwen3-0.6B/1.7B 或 Llama-3.2-1B Q4_0/Q6_K）：pp128 **~300–800 tok/s**，
  tg64 **~10–30 tok/s**（8+ Gen 1 / v69 用 HVX+FP16 HMX，无 QNN 那种图编译；参考 mainline v73
  手机 tg 约 10–25 tok/s；v69 可能偏慢）。CPU 基线（`-ngl 0`）~5–15 tok/s tg；预计 NPU 比 CPU 快 1.5–3×。
- 预计日志出现 `Hexagon Arch: v69 (0x8c69)` / `HTP0`，`libggml-htp-v69.so` loaded；单 session；
  MBUF 默认 256 MiB；`ADSP_LIBRARY_PATH` 需指到库目录（或 `GGML_HEXAGON_*` env）。
- 红灯条件：session open 失败（0x80000406 类）或所有 MUL_MAT 失败/回落 CPU（v69 内核只选了
  SM8450 调参导致 SM8475 崩溃）、或 FastRPC 在 Android 15 权限/SELinux 拒绝 `/data/local/tmp`
  下 skel 加载。若红灯，记录错误码+logcat。

**C. Whisper 走这条路（静态评估）——预计“可行但非 drop-in”，FFN/attention 大头在 HTP**

- Whisper medium / large-v3-turbo 的算子构成（按 whisper.cpp / ggml 0.9.4 图）预计：
  - encoder：每层 2×MUL_MAT（qkv/out、fc1/fc2）+ 2×MUL_MAT self-attn（QK^T / AV，或
    GGML_OP_MUL_MAT 走 FA 路径——whisper.cpp 用 `ggml_flash_attn_ext` 仅在开启 flash_attn 时；
    CPU 默认路径是 MUL_MAT+SOFT_MAX+MUL_MAT）→ ~4–6 个大 MUL_MAT/层 + 2–3 个 conv（首层
    conv1d/conv2d：ggml_conv_1d → IM2COL/ CONV_2D 视 backend）。总 MUL_MAT 占比预计 ~50–70% FLOPs；
  - decoder：self-attn（含 causal mask）+ cross-attn（K/V 来自 encoder 固定）+ FFN，每层 4–6×MUL_MAT
    + SOFT_MAX/ADD/MUL/NORM；cross-attn K/V 不重算。
  - 其余：NORM、SOFT_MAX、GELU、ADD、MUL、SCALE、CPY/CONT/VIEW/RESHAPE/PERMUTE/CONT。
- ggml-hexagon 支持面（预计）：MUL_MAT（q4_0/q4_1/q4_k/q5_k/q6_k/q8_0，v69 加 FP16 HMX）、
  FLASH_ATTN_EXT、ADD/MUL/CPY/CONT、RMS_NORM/（LFLAT 无）、SOFT_MAX（部分）、GELU/UNARY（可能 ashore）、
  CONV_2D（PR 明确 v69 **不支持** CONV_2D/3D → CPU fallback）。→ 预计 Whisper 大头在 HTP，
  conv 前端的 2–3 个 conv（0.74 s 是 Vulkan 实测，CPU 估 ~0.1–0.3 s）和少量 norm/softmax 在 CPU。
  预计 encoder 0.1–0.4 s（small/medium 在 HTP 上） vs 现 Vulkan medium 26.1 s，是数量级提速。
- **量化**：PR v69 快路径明确列 q4_0/q4_1/q4_k/q5_k/q6_k；我们的 `ggml-medium-q5_0.bin` 和
  `ggml-large-v3-turbo-q5_0.bin` 是 **Q5_0** → 若 Q5_0 无通用 get_rows/mul_mat 路径则
  **不可直接用** → 方案：转成 Q5_K/Q6_K/Q4_0/Q8_0（体积：medium 515 MB Q5_0 → Q4_0 ~450 MB、
  Q5_K ~540 MB、Q8_0 ~830 MB；需评估精度/速度；HF 上有 whisper.cpp 系 GGUF 或自己用
  llama.cpp/whisper.cpp 量化工具转，但 whisper.cpp 的 gguf quantize 是自带脚本？→ 需核实），
  或给 ggml-hex 加 Q5_0 内核（~2–5 人日，HVX 反量化 + MUL_MAT 复用 q5_k 结构，风险中）。
- 集成：whisper.cpp pinned ggml 0.9.4（比 ggml-hexagon 依赖的 ggml 新版本旧很多）→ 直接回移
  ggml-hexagon backend 需适配 ggml 版本 API 差异（`ggml_backend_*` registry、sched、`ggml_flash_attn_ext`、
  `ggml_backend_buffer_type`、op params 等），预计 5–15 人日大改；备选：在 llama.cpp 树里跑最小
  whisper 图 runner，或等 PR 合并后升 whisper.cpp 的 ggml。预计工作量 3–4 档方案（见正文）。
  **预计结论**：技术可行，但不建议短期硬移植；先做 Q5_K 重转 + llama.cpp 树内最小 runner 验证，
  或等 PR 合并后随 whisper.cpp 升级。

**预计花费时间**：A 0.5–1 h（下载+构建），B 1–2 h（模型下载+真机），C 静态 1–2 h；总 3–5 h（<1 天软限时）。

---

## 实测（2026-12-19 02:10–02:47，本机 x86_64 Arch + 真机 b01b1c26）

### A. 工具链 / 构建 —— 通（完全绕开 docker，未改系统）

| 项 | 预测 | 实测 |
|---|---|---|
| 镜像获取方式 | bwrap + 手动 OCI 拉取（无需 qemu） | ✅ 匿名 GHCR token + registry v2 blob（`fetch_layers.sh`，断线续传 `-C -` 重试 5 次内完成）；`arm64-android:v0.8` index 的 **`linux/amd64`** manifest 有效，**11 层 / 2,455,368,382 B**，全部取到并解到 `/home/cww/Downloads/npu-gguf/rootfs`（7.1 GB） |
| rootfs 内容 | Hexagon SDK + NDK | ✅ Debian 13 trixie；`/opt/hexagon/6.7.0.0`（SDK 6.7.0.1，HEXAGON_Tools 21.0.04，**`hexagon-clang` 是 x86_64 ELF**，实测 `QuIC LLVM Hexagon Clang version 21.0.04`，target 含 `v69`/`computev69`）；`/opt/android-ndk-r29`；`tools/android-ndk-r27d`。最终**用 host 已装 NDK 27.0.12077973**（`ANDROID_NDK` 覆盖），rootfs 只提供 SDK + cmake/ninja |
| 构建脚手架 | bwrap + CMake preset | ✅ `docs/npu-gguf/scripts/build_llama_hexagon.sh`：`bwrap --ro-bind / / --bind $ROOT $ROOT --bind $SRC $SRC ...`（必须 `--bind` 构建目录，否则不可写）；CMake 3.31.6 + Ninja；`-DGGML_HEXAGON=ON -DGGML_OPENCL=OFF -DHEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0 -DHEXAGON_TOOLS_ROOT=/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04 -DPREBUILT_LIB_DIR=android_aarch64` |
| 构建中踩的坑 | — | ① `hexagon_fun.cmake` 用 `string(FIND)` 检查 `PREBUILT_LIB_DIR`，不传会报错 → 显式传 `android_aarch64`；② 目标名没有 `llama-cli`，是 **`llama-completion`**；③ 只构建 v69 时 `cmake --install` 会因找 `libggml-htp-v73.so` 等返回 rc=1（无害，产物已在 `build-android/bin/` 与 `pkg-android/lib/`）；④ 二进制无 RPATH → 运行需 `LD_LIBRARY_PATH` + `GGML_HEXAGON_LIBHTP_DIR`（`runner.sh`） |
| 产物 | libggml-hexagon.so / libggml-htp-v69.so / llama-bench / llama-cli / test-backend-ops | ✅ `libggml-hexagon.so` 7,225,208 B（ARM aarch64）；`libggml-htp-v69.so` 1,755,240 B（**ELF 32-bit LSB, QUALCOMM DSP6**）；`llama-bench` / `llama-completion` / `test-backend-ops` / `llama-quantize`（aarch64 Android 34）。sha256 前缀：hexagon `d33c31a85362f492`、htp-v69 `f4a7779db54c2709`、bench `e7f6d3cc06ebeb92`、ops `1b7f61f624dbfd55` |
| 源码 | `log2/llama.cpp` @ `hexagon-v69-support` | ✅ HEAD `fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee`（2026-12-15，PR #34082 仍 open；+837/−121/27 文件/14 commits），ggml 1.2.0 |
| 耗时 | 20–40 min | 下载+解层 ~16 min（02:10–02:26，GHCR 多次 TLS EOF 重试），构建 ~2 min（02:23–02:25，20 核） |

### B. 真机验证（b01b1c26，SM8475/HTP v69/Android 15）—— 全绿

**启动与会话**（`results/ops_first_session_open.txt`、`results/bench_qwen05_q4_htp_htp0.txt`）：
- `ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.`
- `ggml-hex: v69 uses FP16 HMX matmul/GDN/FA (capping MM_SELECT=2, FA_SELECT=2, LI_SELECT=1)`
- `ggml-hex: Hexagon Arch version v69, DMA64 disabled`
- `ggml-hex: device 0: HTP0 (phys=0, virt=0, domain=cdsp:3)`；`HTP0 hwinfo: threads 6, hvx 4, hmx 1, vtcm 8 MB`（与 SM8475 规格一致）
- skel 加载：`file:////data/local/tmp/hearth-r5-npu-gguf/lib/libggml-htp-v69.so?...&_dom=cdsp&_session=0`，handle `0xb40000766f8d8850`；`power mode: burst`；`op batching: n-bufs 64 n-tensors 8206 n-ops 2048 vmem 3137380352`；`rpcmem_alloc2 not found, falling back to rpcmem_alloc`（良性）；无 SELinux/权限错误，无 0x80000406。

**`test-backend-ops -b HTP0`**（原始输出在 `results/`）：

| 套件 | 预测 | 实测 | 说明 |
|---|---|---|---|
| `-o MUL_MAT` | 大比例通过（作者 SM8450 2173/2173） | **2173/2173 passed，0 FAIL** | 与作者 SM8450 数字完全一致；q5_0 **56 OK** / 7 not supported，q4_0 83/77，q5_1 49/7，q4_K 102/84，q5_K 78/14，q6_K 55/17，q8_0 86/80，f16 403/3，f32 405/6；tq1_0/tq2_0/q1_*/iq1_*/iq2_xs/iq2_s/iq3_*/ptq1_0 全部 not supported |
| `-o FLASH_ATTN_EXT` | 3562/3563，1 个 mask/布局 case 失败 | **3562/3563 passed**；唯一 FAIL：`FLASH_ATTN_EXT(hs=128,nh=2,gqa=3,kv=768,nb=1,n_stream=2,n_bins=17,kv_rows=0,sinks=0,type_KV=f16,logit_softcap=0.0,mask_row=1,causal=0,n_kv_max=0)` ERR=1.0 > 5e-4 — **streaming/sink 边角 case，与 Whisper 无关**；2668 个 "not supported" 被跳过（多为 sink/bins 组合） |
| `-o "NORM\|CPY\|GET_ROWS\|IM2COL\|UNARY"`（正则连带匹配 RMS_NORM/NORM_SCALE/IM2COL_3D 等） | — | **3201/3206 passed**；5 FAIL 均为非 Whisper op：3× `UNARY_SCALE_FUSION(TANH,f16)`（err ~0.0021 > 5e-5）、2× `RMS_NORM_MUL_ROPE` 融合 SET_ROWS（err 1–2e-7 > 1e-7）。逐 op OK：IM2COL **115/115**（IM2COL_3D 2051 OK）、NORM 51 OK/10 ns（仅 f32 非连续 + bf16）、CPY 145 OK/515 ns（ns 全是 bf16 / 量化目标类型；**f32↔f16 CPY 全部 OK**，含 permute [0,2,1,3]）、GET_ROWS 110 OK/164 ns（f16/f32 表 OK；ns 为其它量化表类型）、GELU 等 unary 全部 OK |

**`llama-bench`（`-r 3`，`-p 128 -n 64`，默认 `-fa auto`；原始 `results/bench_batch1.txt` / `bench_batch2.txt`）**：

| 模型（GGUF） | 量化 | 设备 | pp128 (tok/s) | tg64 (tok/s) | 备注 |
|---|---|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct (630M) | Q4_0 | **HTP0** | **2843.2 ± 5.7** | **62.3 ± 0.2** | `-ngl 99 -dev HTP0` |
| Qwen2.5-0.5B-Instruct | Q4_0 | CPU (`-dev HTP0 -ngl 0`) | 346.3 ± 4.7 | 19.2 ± 1.2 | **NPU/CPU = 8.2× pp，3.2× tg** |
| Qwen2.5-0.5B-Instruct | Q5_0 | **HTP0** | 2200.7 ± 5.8 | 51.2 ± 0.2 | **Q5_0 原生可用** |
| Qwen2.5-0.5B-Instruct | Q6_K | **HTP0** | 2193.3 ± 2.6 | 45.1 ± 0.05 | K-quant 正常 |
| Llama-3.2-1B-Instruct (1.24B) | Q4_0 | **HTP0** | **1709.0 ± 5.0** | **31.1 ± 0.1** | 730 MiB 权重 > MBUF 256 MiB 默认 → 大模型分块映射正常 |
| Llama-3.2-1B-Instruct | Q4_0 | CPU | 144.9 ± 5.0 | 20.3 ± 0.9 | NPU/CPU = 11.8× pp，1.5× tg |

- **对比预测**：pp 1709–2843 vs 预测 300–800（**高 3–8×**）；tg 31–62 vs 预测 10–30（**高 2–5×**）；CPU 基线 tg 19–20 vs 预测 5–15（偏高，CPU 8 线程 + repack 也不错）。NPU/CPU 加速比预测 1.5–3× 仅对 decode 成立，prefill 达 8–12×。
- **FA 实测**（Qwen0.5B Q5_0，`-p 512 -n 64`，`results/` 中命令见 §7）：`-fa on` pp512 **2942.5** / tg **53.8**；`-fa off` pp512 **1309.2** / tg **39.2** → 真实模型的 causal-mask FLASH_ATTN_EXT 确实在 HTP 上跑且生效（2.2× pp、1.37× tg）。
- **端到端文本生成（llama-completion，`-ngl 99 --device HTP0`）**：Qwen2.5-0.5B Q5_0 → “The capital of France is Paris. It is also the largest city in Europe and the 15th-largest city in the world by population…”，Llama-3.2-1B Q4_0 → “Paris. … [end of text]” — 数值正确、输出通顺（FP16 HMX + HVX FA 数值可信）。`eval time 88.84 ms / 4 runs (22.21 ms per token, 45.02 tok/s)`。
- **有效带宽推算**：Llama-1B Q4_0 730 MB / 31.1 tok/s ⇒ ~22.6 GB/s 权重读带宽；Qwen0.5B Q5_0 prefill 512 tokens 时 FLOPs≈2×630M×512=645 GFLOP / 0.174 s ⇒ ~3.7 TFLOPS 有效。这是 §C 估算 Whisper 速度的依据。
- `--list-devices`：仅 `HTP0: Hexagon (0 MiB, 0 MiB free)`（不报告显存 → `--fit` 警告；不影响显式 `-ngl 99`）。

### C. Whisper 静态可行性（详细算子清单/依据见 `notes/whisper-ops.md`）

**C.1 图枚举（whisper.cpp pinned ggml 0.9.2，默认 `flash_attn=true`）**

- **conv 图**（每 30 s 窗口 1 次）：`ggml_conv_1d_ph` = `IM2COL`(F16) + `MUL_MAT`，**不是 CONV_2D**。
  2×IM2COL + 2×MUL_MAT（K=240 / 3072）+ 2×ADD + 2×GELU；≈10 GFLOP（conv1 0.74 GF + conv2 9.4 GF）。
- **encoder**（medium L=24, state=1024, head=16, head_dim=64, ctx=1500）：每层 6×MUL_MAT（q/k/v/out + fc1/fc2）+ 1×FLASH_ATTN_EXT（无 mask，K/V F16 pad 1536）+ 2×NORM(LayerNorm) + 2×MUL + 9×ADD + 1×GELU + 2×CPY（K/V F32→F16 view）。总计 MUL_MAT 144、FA 24、NORM 49、MUL 49、ADD ~217、GELU 24、CPY 49；**≈1.13 TFLOP/窗口**（large-v3-turbo L=32/state=1280 ≈ **2.26 TFLOP**）。
- **cross 图**（每窗口 1 次，每 decoder 层）：2×MUL_MAT（M=1500）+ SCALE + ADD + 2×CPY；medium 共 48×MUL_MAT，≈0.30 TFLOP。
- **decoder**（每 token 步，tg 时 M=1）：每层 8×MUL_MAT + 2×FLASH_ATTN_EXT（self：F16 causal mask 广播 [n_kv,32pad,1]；cross：无 mask, K/V [64,1536,16]）+ 3×NORM + 3×MUL + 13×ADD + 2×SCALE + 1×GELU + 2×CPY；图外 2×GET_ROWS + CAST(mask→F16)=CPY + 末尾 NORM/MUL/ADD + logits MUL_MAT(51865×1024)。medium 每步 MUL_MAT 193、FA 48、NORM 73；≈0.9 GFLOP/步但权重读 ~290 MB/步 → **带宽受限**。
- large-v3-turbo：encoder 32 层（state 1280，head 20，ffn 5120）+ decoder 仅 4 层（state 1280）。

**C.2 对照 PR #34082 v69 `supports_op`（`ggml/src/ggml-hexagon/htp-kparams.cpp` + 实测）**

| Whisper op | v69 原生？ | 依据 |
|---|---|---|
| MUL_MAT F16/F32 + Q5_0/Q4_0/Q5_K/Q6_K/Q8_0… | ✅ | `htp_matmul_check_types`，FP16 HMX（`MM_SELECT=2`）；Q5_0 tiled（`TILE_SIZE_Q5_0=704`，`dequantize_tiled_weight_to_fp16_task_q5_0`）；实测 MUL_MAT 2173/2173 |
| FLASH_ATTN_EXT（encoder 无 mask M=1500） | ✅ HMX | `htp_flash_attn_is_hmx_eligible`：M>1、DK=DV=64、K/V F16、G=1、`FA_SELECT=2`（FP16 HMX）；实测 3562/3563 |
| FLASH_ATTN_EXT（decoder self，mask F16，M=1） | ✅ HVX | M=1、S=n_kv≤448<512 → 非 HMX 的 HVX FA 路径，支持 mask（含广播）；`-fa on` 实测更快 |
| FLASH_ATTN_EXT（decoder cross，无 mask，M=1） | ✅ HMX | S=1536≥512 → HMX eligible |
| NORM（LayerNorm） | ✅ | 实测 NORM 51 OK（仅 f32 非连续/bf16 not supported） |
| MUL / ADD / SCALE | ✅ | 实测 & 真实模型通过 |
| UNARY GELU | ✅ | 实测 GELU OK |
| IM2COL（conv） | ✅ | 实测 IM2COL 115/115 OK（IM2COL_3D 2051 OK） |
| CPY（K/V F32→F16 cast 到 view） | ✅（f32↔f16）/ ⚠️（非连续或偏移 view 待整机验证） | 实测 f32↔f16 CPY 全 OK；backend 对 view 行连续性有要求 |
| GET_ROWS（d_te/d_pe 表 + I32 索引） | ✅ | 实测 GET_ROWS 110 OK（f16/f32 表） |
| RESHAPE/VIEW/PERMUTE/TRANSPOSE | ✅ 空 op | `ggml_op_is_empty` |
| CONV_2D/CONV_3D | ❌ v69 回 CPU | `opt_arch < 73` 禁用 HMX conv；**Whisper 不用**（conv_1d→IM2COL+MUL_MAT） |

**结论**：按 FLOPs 计 **>99% 的算子在 HTP 上有原生 v69 内核**（FP16 HMX matmul/FA + HVX FA + NORM/IM2COL/CPY/GET_ROWS）。可能回 CPU 的只有：conv1 的 im2col-MUL_MAT（K=240，非 32 对齐 → 可能落 `htp_matmul_flat_k_pad` 或 CPU；0.74 GF，CPU ~30–100 ms/窗口）、部分 K/V CPY view（CPU memcpy 数十 ms）、以及图外的 mask cast。**PR 的两条限制（CONV_2D/3D CPU、单 session）对 Whisper 无实质影响**：Whisper 只用 IM2COL；单模型单 session 足够。MBUF 256 MiB 默认上限：实测 730 MiB 的 Llama-1B Q4_0 正常加载运行 → 大模型缓冲分块映射 OK，medium Q5_0 515 MB 无碍。

**C.3 量化（Q5_0 问题）—— 实测推翻预测中的担忧：Q5_0 原生支持，无需换量化**

- 预测说“Q5_0 若没有快路径需转 Q5_K/Q4_0/Q8_0 或补内核（2–5 人日）”。
- 实测：PR 分支 v69 的 `htp-matmul-check-types` 明确包含 **Q5_0**（tiled 格式 + `dequantize_tiled_weight_to_fp16_task_q5_0` 进 FP16 HMX）；`test-backend-ops` q5_0 **56 OK**；真机 Qwen2.5-0.5B **Q5_0**（462 MiB，5.2 bits/w）**pp128 2200.7 / tg64 51.2 tok/s**，相对 Q4_0（2843/62.3）仅慢 18–23%，符合体积比。**→ Hearth 现有 `ggml-medium-q5_0.bin` / `ggml-large-v3-turbo-q5_0.bin` 的量化类型可以直接沿用；Q5_0 内核工作量为 0。**
- 剩下的**格式**问题：Hearth 模型是 whisper.cpp 的 legacy `.bin`（`lmgg`），不是 GGUF。集成路径若是“升级 whisper.cpp 的 ggml + 新 ggml-hexagon backend”，则 whisper.cpp 仍读 `.bin`，张量布局与后端无关 → 无需转 GGUF；若走“llama.cpp 树内最小 whisper runner”，则需 `convert-h5-to-gguf.py` + `llama-quantize`（或 whisper.cpp 的 quantize 工具）重出 GGUF（Q5_0 可直接产出），0 代码改动，仅重测精度。

**C.4 集成方案 / 工作量（单人，含验证）**

关键事实：Hearth pin 的 whisper.cpp 自带**旧版 ggml-hexagon**（ggml 0.9.2：`ggml-hexagon.cpp` + htp/{act,binary,matmul,rope,softmax,unary}-ops.c），但无 htp-kparams/HMX/FA/NORM/CPY/GET_ROWS/IM2COL，matmul 只支持 Q4_0/Q8_0/MXFP4/F16，CMake 只编 `htp-v73/v75/v79/v81`（**没有 v69**，`opt_arch=69` 会找不存在的 `.so`）。PR #34082 的 backend 基于 ggml 1.2.0（~10 host 文件 + `htp/` 43 个 C 文件），依赖 ggml 1.2 的 op/params/repack API；**回移到 ggml 0.9.2 = 重写 backend（不现实）**。

| 档 | 方案 | 人日 | 风险 | 说明 |
|---|---|---:|---|---|
| A | **等 PR #34082 合并 → whisper.cpp 上游 `ggml` 同步 → 把 `v69` 加进 `ggml-hexagon/CMakeLists.txt` skel 列表并重打包** | 0.5–1 天（同步后） | 中：PR 仍 open（2026-12-15 后无更新）；whisper.cpp 同步 ggml 时间不确定；Hearth 需合上游 whisper.cpp + 重放 vk11 补丁 | 长期正路，成本最小 |
| B | **把 Hearth whisper.cpp 的 ggml 升到 llama.cpp ggml 1.2.0（含 PR v69）+ 重放 Vulkan vk11 补丁** | 3–6 天（+1–3 天解决 vk11 冲突） | 高：vk11 大改基于旧 ggml-vulkan，上游已大变 | 收益大（直接复用 whisper.cpp 全栈 + 现有 `.bin` 加载），回归面大 |
| C | **在 llama.cpp 树（已含 ggml 1.2 + hexagon + cpu）做最小 whisper 图 runner**：搬 whisper.cpp 的 conv/encoder/cross/decoder 建图 + tokenizer/解码循环（~600 行）+ GGUF 权重 | POC 1–2 天；产品化 +JNI/模型分发 3–5 天 | 中：需重出 GGUF、单独分发二进制；但不动 Hearth pin | **推荐先做**：能最快量出 v69 上 Whisper 真实速度/精度 |
| D | 给旧 ggml-hexagon 手工补 v69+HMX+FA+NORM+CPY+... | 15–30+ 天 | 极高 | 等于重写 backend，不建议 |
| E | 只把旧 ggml-hexagon 编出 v69 skel 凑合用 | 3–5 天 | 高且差 | 无 HMX/FA/k-quant，LayerNorm 必回 CPU，大概率不如 C |

**C.5 预计 Whisper 实测性能（从 B 的实测外推）**

- encoder medium 1.13 TF @ ~3.7 TFLOPS（实测 prefill 有效算力）≈ **0.3 s**；large-v3-turbo 2.26 TF ≈ **0.6 s**；加 attention/调度开销 ➜ medium **~0.3–0.6 s**，turbo **~0.6–1.0 s**/窗口。
- decoder：medium 每 token 读 ~290 MB Q5_0 解码器权重 @ ~22.6 GB/s（实测 Llama-1B tg 带宽）⇒ 带宽下界 ~13 ms/token、加上 48 个 FA + 193 MUL_MAT 小图开销 → **~20–45 tok/s**（32 token 窗口 ~0.7–1.5 s）。large-v3-turbo 仅 4 层（解码器权重 ~120–150 MB）→ **~50–80 tok/s**（32 token ~0.4–0.7 s）。
- **每 30 s 窗口合计：medium ~1.2–2.2 s，large-v3-turbo ~1.0–1.7 s**（对比本仓库 Vulkan medium 26.1 s/窗口；对比 item 94 的 QNN medium w8a16 2.57 s/窗口，**同量级甚至更快**）。这是静态外推，需方案 C POC 实测确认（尤其是 encoder attention 与 CPY view 是否被 CPU 拖延）。

### 汇总对比表（预测 vs 实测）

| 维度 | 预测 | 实测 | 偏差 |
|---|---|---|---|
| A 工具链 | bwrap 手动 OCI 可行，20–40 min | ✅ 可行，下载+解层 16 min + 构建 2 min；dirty 点：`PREBUILT_LIB_DIR`、`llama-completion` 目标名、install rc=1 | 符合 |
| HTP session / 架构日志 | v69 0x8c69，`libggml-htp-v69.so` 加载 | ✅ 完全一致，`threads 6 hvx 4 hmx 1 vtcm 8MB`，`DMA64 disabled`，session handle 0x…8850 | 符合 |
| op 通过率 | 90%+，可能 1–2 FA mask 失败 | MUL_MAT **2173/2173**（100%）；FA **3562/3563**（99.97%，仅 streaming/sink case）；NORM/CPY/GET_ROWS/IM2COL/UNARY **3201/3206**（99.8%，5 个均非 Whisper op） | 略好 |
| llama-bench pp128 | 300–800 tok/s | **1709–2843 tok/s** | **高 3–8×** |
| llama-bench tg64 | 10–30 tok/s | **31–62 tok/s** | **高 2–5×** |
| NPU vs CPU | 1.5–3× | pp **8–12×**；tg **3.2×**（Qwen0.5B Q4_0）/ **1.5×**（Llama1B） | 符合/更好 |
| FA on HTP | 预期走 HMX/HVX | `-fa on` vs `-fa off`：pp 2942 vs 1309（2.2×），tg 53.8 vs 39.2（1.37×） | 新增证据 |
| Q5_0 | 担心不支持 → 转 Q5_K 或补内核 2–5 人日 | **原生支持且快**（Qwen0.5B Q5_0 51.2 tok/s；q5_0 56 OK） | **预测错误，好方向** |
| Whisper conv | `ggml_conv_1d_ph` → IM2COL+MUL_MAT，非 CONV_2D | ✅ 确认；IM2COL 115/115 OK，NORM/CPY f32↔f16/GET_ROWS 均 OK；>99% FLOPs 有 v69 原生内核 | 符合 |
| Whisper 集成 | 非 drop-in，5–15 人日硬移植 | ✅ 确认；分档 A 0.5–1d（等合并）/ B 3–6d（升 ggml）/ C 1–2d POC、3–5d 产品化 / D 15–30d / E 3–5d；**推荐 C POC → A** | 更具体 |
| Whisper 速度外推 | encoder 0.1–0.4 s | medium encoder ~0.3–0.6 s，turbo ~0.6–1.0 s；整窗 medium ~1.2–2.2 s，turbo ~1.0–1.7 s | 同量级 |
| 耗时 | A 0.5–1 h + B 1–2 h + C 1–2 h = 3–5 h | 全程 **~45 min**（02:10–02:47，含下载/构建/真机/清理） | 快于预计 |

### 复盘卡（retrospective card）

- **做对了什么**：先查 OCI index 找到 `linux/amd64` manifest（省掉 qemu）；用 `bwrap` 只读绑根 + 绑构建目录，零系统改动；先做 `test-backend-ops -o MUL_MAT` 拿作者基准（2173）验证内核与 session；所有 adb 走 `flock /tmp/hearth-phone.lock`，模型/脚本一次打包推送，设备端批量脚本后台跑 = 不长时间占锁。
- **意外收获**：① v69 FP16 HMX 的实测吞吐（3.7 TFLOPS prefill、22.6 GB/s 权重带宽）比论文级预期高一个档，中型 Whisper 在通用运行时上已接近 QNN w8a16 预编译方案；② **Q5_0 原生支持**，Hearth 现有 Q5_0 模型不用重转；③ 730 MiB 模型在默认 MBUF 256 MiB 下正常 loading/推理，大模型无碍。
- **踩的坑**：① GHCR 层下载反复 `curl (56) TLS EOF`，用 `curl -C -` + 循环重试（最多 5 次/层）解决；② `hexagon_fun.cmake` 必须传 `PREBUILT_LIB_DIR`；③ 构建目标是 `llama-completion` 不是 `llama-cli`；④ 设备上 `llama-bench -dev CPU` 无效，CPU 基线要用 `-dev HTP0 -ngl 0`；⑤ `runner.sh` 会 `cd` 到 lib 目录，模型路径必须绝对路径；⑥ 重复的 FA 测试占住 HTP 单 session 会阻塞其它进程（已 kill pid 29735 释放）；⑦ 删 rootfs 前需 `chmod -R u+w`（解层保留只读目录权限）。
- **没解决的 / 风险**：① PR #34082 仍 open，无 merge 时间表；② Whisper 真实速度/CPY-view 是否回 CPU/数值精度仅在 llama 模型上验证，Whisper 图需 POC（方案 C）实测；③ llama-bench 显示 `HTP0` 不报显存（0 MiB free），`--fit` 不可用，需手动 `-ngl 99`；④ 输出文字验证只做了 2 条短 prompt（Paris），未做长上下文/多语言回归；⑤ v69 无 CONV_2D（对 Whisper 无影响，但其它 CNN/音频前端模型有影响）。
- **下一步建议**：① 立即派 1–2 天 POC（方案 C）：在 llama.cpp 树上把 whisper medium Q5_0 GGUF 的 encoder 跑在 HTP0，量 encoder 延迟 + 输出与 CPU 对比（WER/余弦）；② 同时订阅 PR #34082 合并，合并后走方案 A（whisper.cpp sync + 加 v69 skel）；③ POC 成功后评估 B（升 Hearth whisper.cpp ggml）或把 C 产品化为可选 `libhearth-whisper-hexagon.so`（3–5 天）。
- **清理**：见 §8；设备目录已 `rm -rf`；host 删除 oci/rootfs/build-android/models（~12.1 GB），保留 `src/llama.cpp`（254 MB）、`artifacts/`（173 MB，编译产物）、`logs/`（52 KB）。

---

## 1. 结论速览

1. **通用 GGUF NPU 运行时在 b01b1c26 上成立**：PR #34082 `log2:hexagon-v69-support` @ `fe27d4c` 在本机横编（bwrap + 官方 `snapdragon-toolchain/arm64-android:v0.8` amd64 层，零系统改动），真机 `HTP0` v69 会话正常（FP16 HMX，`threads 6 hvx 4 hmx 1 vtcm 8 MB`），`MUL_MAT 2173/2173`、`FLASH_ATTN_EXT 3562/3563`、NORM/CPY/GET_ROWS/IM2COL/UNARY 3201/3206；**Qwen2.5-0.5B Q4_0 pp128 2843 / tg64 62.3 tok/s，Llama-3.2-1B Q4_0 1709 / 31.1 tok/s，Q5_0 51.2 / Q6_K 45.1 tok/s**，相对 CPU 基线 pp 8–12×、tg 1.5–3.2×；输出文本正确。**Q5_0 原生支持**（无需转量化）。
2. **Whisper 可行但非 drop-in**：静态图枚举 + PR `supports_op` + 实测 op：>99% FLOPs 落在 v69 原生内核（MUL_MAT/FA/NORM/IM2COL/CPY/GET_ROWS 全支持；`ggml_conv_1d_ph` 走 IM2COL 不走 CONV_2D；单 session/MBUF 256 MiB 无碍）。障碍是 **Hearth pin 的 whisper.cpp 只有旧版 ggml 0.9.2 的 ggml-hexagon（无 v69/HMX/FA/k-quant）**，而 PR backend 依赖 ggml 1.2.0。
3. **建议路径**：先做 **方案 C POC（1–2 人日，llama.cpp 树内最小 Whisper 图 runner，实测 encoder/decoder 速度与精度）**，同时等 PR #34082 合并后走 **方案 A（whisper.cpp 同步 ggml + 加 v69 skel，0.5–1 人日）**；不建议 D/E。静态外推 medium 整窗 **~1.2–2.2 s**，large-v3-turbo **~1.0–1.7 s**（vs Vulkan medium 26.1 s；QNN medium w8a16 2.57 s）。

## 2. 环境与来源

- Host：Arch x86_64，20 核；无 docker/skopeo/crane/umoci/proot，无非交互 sudo；有 `bwrap 0.13.1`、`unshare`、`chroot`、`qemu-aarch64 11.1.4`（未用）、`curl`、`git`、`python3`、`jq`、`adb`；Android SDK NDK 27.0.12077973。
- 设备：`b01b1c26` Redmi K60（SM8475 / taro / HTP v69 / Android 15 / SDK 35）。
- 工具链镜像：`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`（amd64 manifest；Debian 13；Hexagon SDK 6.7.0.1 / Tools 21.0.04；NDK r29 内置，实际用 host NDK r27c）。
- 源码：`https://github.com/log2/llama.cpp` 分支 `hexagon-v69-support` @ `fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee`；PR https://github.com/ggml-org/llama.cpp/pull/34082 （open，base `3f4c934`，+837/−121，27 文件，14 commits，2026-12-15 更新）。
- 社区参考（背景）：llama.cpp PR #17394（Hexagon 后端早期）、discussion #18855（Snapdragon 后端讨论）、`kan-linux/ggml-hexagon`、`TriDefender/llama.cpp-snapdragon_kernels` 发布、`avisre/snapdragon-npu-llm`；本报告结论均基于本地实测与该 PR 源码。
- 模型：GGUF 权重来自 Hugging Face（Qwen2.5-0.5B-Instruct Q4_0/Q5_0/Q6_K、Llama-3.2-1B-Instruct Q4_0；sha256 见 `fetch_models.sh`，已随 models/ 删除）。

## 3. 产物与文件清单（仓库内）

```
docs/npu-gguf/
├── REPORT.md                      # 本文件（同步 /tmp/hearth-whisper-r5-npu-gguf.md）
├── notes/whisper-ops.md           # Whisper 图算子枚举 + v69 supports_op 对照 + 量化/集成/限制
├── results/
│   ├── ops_first_session_open.txt # 首次 HTP0 会话/架构/HW info 日志
│   ├── ops_mulmat.txt             # test-backend-ops -o MUL_MAT（2173/2173）
│   ├── ops_fa.txt                 # test-backend-ops -o FLASH_ATTN_EXT 完整（3562/3563）
│   ├── ops_NORM_CPY_GET_ROWS_IM2COL_UNARY.txt  # 3201/3206（5 个非 Whisper op 失败）
│   ├── bench_qwen05_q4_htp_htp0.txt / bench_batch1.txt / bench_batch2.txt / verbose_trace.txt
│   └── build_llama_hexagon.log    # CMake 构建日志
└── scripts/
    ├── fetch_layers.sh            # 匿名 GHCR token + 层下载（断点续传）
    ├── extract_toolchain.sh       # OCI 索引解析/层解包/rootfs 还原完整配方
    ├── build_llama_hexagon.sh     # bwrap + Hexagon SDK + NDK 27 横编（v69/hexagon/bench/ops/completion/quantize）
    ├── runner.sh                  # 设备端 LD_LIBRARY_PATH/GGML_HEXAGON_LIBHTP_DIR 启动器
    └── device_batch{1..4}.sh      # 设备端批量 benchmark（cpu 基线/q5_0/q6_k/llama1b/op 测试/fa on-off）
```

主机大文件（不入 git）：`/home/cww/Downloads/npu-gguf/`（`artifacts/` 含 `libggml-hexagon.so`、`libggml-htp-v69.so`、`llama-bench`、`llama-completion`、`test-backend-ops`、`llama-quantize`；`src/llama.cpp`；`logs/`；脚本）。

## 4. 可复现步骤（核心命令）

```bash
# 1) 拉取并解出工具链 rootfs（x86_64 上运行；需要网络到 ghcr.io）
bash docs/npu-gguf/scripts/extract_toolchain.sh        # 内部使用 fetch_layers.sh（匿名 token + 续传）
# rootfs 就绪: /home/cww/Downloads/npu-gguf/rootfs (Debian 13 + /opt/hexagon/6.7.0.0)

# 2) 横编 llama.cpp PR #34082 v69 后端（bwrap，无 sudo/无系统改动）
git clone -b hexagon-v69-support https://github.com/log2/llama.cpp /home/cww/Downloads/npu-gguf/src/llama.cpp
cd /home/cww/Downloads/npu-gguf/src/llama.cpp && git checkout fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee
ANDROID_NDK=$HOME/Android/Sdk/ndk/27.0.12077973 \
  bash docs/npu-gguf/scripts/build_llama_hexagon.sh
# 产物在 /home/cww/Downloads/npu-gguf/artifacts/（libggml-hexagon.so, libggml-htp-v69.so,
#        llama-bench, llama-completion, test-backend-ops, llama-quantize）

# 3) 推送 + 真机验证（adb 必须 flock /tmp/hearth-phone.lock；设备目录用完删除）
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell 'mkdir -p /data/local/tmp/hearth-r5-npu-gguf/{lib,models}'
flock /tmp/hearth-phone.lock adb -s b01b1c26 push artifacts/* /data/local/tmp/hearth-r5-npu-gguf/lib/
flock /tmp/hearth-phone.lock adb -s b01b1c26 push docs/npu-gguf/scripts/runner.sh /data/local/tmp/hearth-r5-npu-gguf/
# 模型：qwen2.5-0.5b-instruct-{q4_0,q5_0,q6_k}.gguf、Llama-3.2-1B-Instruct-Q4_0.gguf → .../models/

# 4) op 测试（设备上）
sh runner.sh ./test-backend-ops -b HTP0 -o MUL_MAT            # 2173/2173
sh runner.sh ./test-backend-ops -b HTP0 -o FLASH_ATTN_EXT     # 3562/3563
sh runner.sh ./test-backend-ops -b HTP0 -o 'NORM|CPY|GET_ROWS|IM2COL|UNARY'  # 3201/3206

# 5) benchmark（设备上；runner.sh 会 cd 到 lib 目录 → 模型用绝对路径）
sh runner.sh ./llama-bench -m /data/local/tmp/hearth-r5-npu-gguf/models/qwen2.5-0.5b-instruct-q4_0.gguf \
   -p 128 -n 64 -ngl 99 -dev HTP0 -r 3                     # 2843.2 / 62.3 tok/s
sh runner.sh ./llama-bench -m .../qwen2.5-0.5b-instruct-q4_0.gguf -p 128 -n 64 -ngl 0 -dev HTP0 -r 3  # CPU 基线 346.3 / 19.2
sh runner.sh ./llama-bench -m .../qwen2.5-0.5b-instruct-q5_0.gguf -p 512 -n 64 -ngl 99 -dev HTP0 -fa on  -r 2  # 2942.5 / 53.8
sh runner.sh ./llama-bench -m .../qwen2.5-0.5b-instruct-q5_0.gguf -p 512 -n 64 -ngl 99 -dev HTP0 -fa off -r 2  # 1309.2 / 39.2
sh runner.sh ./llama-completion -m .../qwen2.5-0.5b-instruct-q5_0.gguf -p 'What is the capital of France?' -n 32 -ngl 99 --device HTP0 -no-cnv

# 6) 回收：设备目录 + host 大文件
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell 'rm -rf /data/local/tmp/hearth-r5-npu-gguf'
```

环境变量要点：`LD_LIBRARY_PATH=<lib dir>`（必须，无 RPATH）、`GGML_HEXAGON_LIBHTP_DIR=<lib dir>`（或同目录自动发现）、可选 `GGML_HEXAGON_*`（DEVICES/ARCH/MBUF/VTCM_SIZE/NHVX/NHMX/POWER_MODE/MM_SELECT/FA_SELECT/LI_SELECT/VERBOSE/PROFILE）；`ADSP_LIBRARY_PATH` 是回退路径。`-dev HTP0 -ngl 99` 显式指定；CPU 基线用 `-dev HTP0 -ngl 0`（`-dev CPU` 无效）。v69 日志应出现 `Hexagon Arch version v69, DMA64 disabled`、`v69 uses FP16 HMX matmul/GDN/FA (capping MM_SELECT=2, FA_SELECT=2, LI_SELECT=1)`、`HTP0 hwinfo: threads 6, hvx 4, hmx 1, vtcm 8 MB`。

## 5. 原始结果摘要（细节在 results/）

- `results/ops_first_session_open.txt`：首次 session open（含 URI `_dom=cdsp&_session=0`、handle）。
- `results/ops_mulmat.txt`：MUL_MAT 2173/2173 OK；`results/ops_fa.txt`：FA 3562/3563 OK（1 个 streaming/sink FAIL）；`results/ops_NORM_CPY_GET_ROWS_IM2COL_UNARY.txt`：3201/3206 OK（5 个非 Whisper op FAIL）。
- `results/bench_batch1.txt`：Qwen0.5B Q5_0 (2200.7/51.2)、Q6_K (2193.3/45.1)、Llama1B Q4_0 (1709.0/31.1) 及一次失败的 `-dev CPU` 调用（已记为教训）。
- `results/bench_batch2.txt`：CPU 基线 Qwen0.5B Q4_0 (346.3/19.2)、Llama1B Q4_0 (144.9/20.3)；`llama-completion` 输出（Paris 正确）。
- `results/bench_qwen05_q4_htp_htp0.txt`：Qwen0.5B Q4_0 HTP0 (2843.2/62.3)。
- FA on/off CSV 在 §B 表（原始 stdout 在 `/tmp/fa_compare.txt`，未入库；命令见 §4）。

## 6. 限制与未做事项

- 仅验证 llama.cpp/Qwen/Llama GGUF；**未在真机跑 Whisper**（Whisper 速度/精度为从实测 llama 吞吐 + 静态图外推，需要方案 C POC 确认）。
- 未验证 Whisper decoder 的 HVX FA 路径在 `n_kv ≤ 448`、F16 广播 causal mask 下的数值（`-fa on` 在 Qwen 上验证了真实模型 + mask 可用，但 whisper 的 mask 布局 [n_kv,32pad,1] 需 POC 单元测试）。
- 未测长上下文（>4k）、多语言、`GGML_HEXAGON_MBUF`/`VTCM_SIZE` 调参、power-mode 变化、Q4_K_M/Q5_K_M 等 K-quant 真机速度（仅 Q6_K 一个 K-quant 样例）。
- 未提交/推送 PR，未触碰其他分支/worktree；未装系统包；未用 Intel iGPU Vulkan/OpenCL；未把大文件入库。
- 社区参考链接未逐一重新抓取验证（PR #34082 已本地 clone 确认 head/base/commit 数；其余为任务给定来源）。

## 7. 清理记录

- 设备：`/data/local/tmp/hearth-r5-npu-gguf/` 已 `rm -rf` 并确认不存在（含 lib/ 173 MB、models/ 2.3 GB、结果文件）。
- Host `/home/cww/Downloads/npu-gguf/`：删除 `oci/` 2.3 GB、`rootfs/` 7.1 GB（先 `chmod -R u+w`）、`build-android/` 516 MB、`models/` 2.2 GB → 释放 **~12.1 GB**；保留 `src/llama.cpp` 254 MB、`artifacts/` 173 MB、`logs/` 52 KB、脚本与 `pkg-android/` 14 MB。`/home` 空闲从 44 GB → **56 GB**（95% used）。
- 仓库 `docs/npu-gguf/` 仅 ~3.5 MB 文本/日志，无大文件、无模型/二进制入库。

## 8. 来源链接

- llama.cpp PR #34082（`log2:hexagon-v69-support`）：https://github.com/ggml-org/llama.cpp/pull/34082
- llama.cpp PR #17394（Hexagon 后端前作）：https://github.com/ggml-org/llama.cpp/pull/17394
- llama.cpp discussion #18855：https://github.com/ggml-org/llama.cpp/discussions/18855
- Snapdragon Toolchain 镜像：`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
- 社区参考：`kan-linux/ggml-hexagon`、`TriDefender/llama.cpp-snapdragon_kernels`、`avisre/snapdragon-npu-llm`
- Hearth 仓库内：`common-jni/src/main/cpp/whisper/upstream/src/whisper.cpp`（ggml 0.9.2）、同目录 `ggml/src/ggml-hexagon/`
- 上一轮 NPU spike 报告：`/tmp/hearth-whisper-r5-npu.md`（QNN/HTP v69 预编译路线，encoder 0.09 s/0.24 s）
