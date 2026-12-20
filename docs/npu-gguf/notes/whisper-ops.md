# Whisper 图算子清单与 ggml-hexagon v69 支持对照（静态分析）

源文件：`common-jni/src/main/cpp/whisper/upstream/src/whisper.cpp`（ggml 0.9.2，Hearth pinned），
`whisper_build_graph_conv/encoder/cross/decoder`（约 L1976–2900）。
对照：`log2/llama.cpp` 分支 `hexagon-v69-support`（PR #34082，head `fe27d4c`，ggml 1.2.0）的
`ggml/src/ggml-hexagon/htp-kparams.cpp`（`supports_op` 的判定全部走 `htp_kparams_check → htp_kparams_solve`）。

hparams：
- medium：`n_mels=80, n_audio_ctx=1500, n_audio_state=1024, n_audio_head=16 (head_dim=64), n_audio_layer=24`；
  `n_text_ctx=448, n_text_state=1024, n_text_head=16, n_text_layer=24, n_ffn=4096, n_vocab=51865`。
- large-v3-turbo：`n_mels=128, n_audio_state=1280, n_audio_head=20 (head_dim=64), n_audio_layer=32`；
  `n_text_state=1280, n_text_head=20, n_text_layer=4, n_ffn=5120, n_vocab=51866`。

## 1. 图与算子（每 30 s 窗口）

### 1.1 conv 图（`whisper_build_graph_conv`，每窗口 1 次）

`ggml_conv_1d_ph` 在 ggml 里 = `ggml_im2col(F16)` + `ggml_mul_mat(im2col, kernel)`，**不是 CONV_2D**：
- conv1：kernel 3×80（K=240），mel F32 [3000,80] → IM2COL F16 [240,3000] → MUL_MAT(im2col, w1[240,1024]) [3000,1024] → ADD b1 → GELU
- conv2：stride 2，kernel 3×1024（K=3072）→ IM2COL F16 [3072,1500] → MUL_MAT [1500,1024] → ADD b2 → GELU 2

| op | 数量 | 说明 |
|---|---:|---|
| IM2COL | 2 | src1 F32 contiguous，dst F16 ✓ |
| MUL_MAT | 2 | src0=im2col F16（**非权重角色**），K=240 / 3072 |
| ADD | 2 | bias 广播 |
| UNARY(GELU) | 2 | |
| RESHAPE/VIEW | 6 | 零开销 |

conv 总计算：conv1 0.74 GFLOP + conv2 9.4 GFLOP ≈ 10 GFLOP（medium），另有 im2col 写出 ~10 MB。

### 1.2 encoder（`whisper_build_graph_encoder`，`flash_attn=true` 默认）每层

| op | 每层数量 | 说明 |
|---|---:|---|
| MUL_MAT | 6 | attn q/k/v + attn_ln_1(proj) + mlp_0 + mlp_1；权重 F16（或量化 GGUF），M=1500 |
| FLASH_ATTN_EXT | 1 | Q [64,1500,16]、K/V [64,1536(pad256),16] F16 view，mask=nullptr |
| NORM | 2 | ggml_norm（LayerNorm），ne0=1024/1280 |
| MUL | 2 | LayerNorm 的 scale |
| ADD | 9 | ln bias×2 + q_b + v_b + proj_b + mlp0_b + mlp1_b + residual×2 |
| UNARY(GELU) | 1 | |
| CPY | 2 | Kcur/Vcur F32 → kv_pad F16 view（1D view，带 offset） |

encoder 尾部：NORM 1 + MUL 1 + ADD 1。开头：`TRANSPOSE(cont)` = CPY 1 + ADD(e_pe) 1。

总数（medium L=24）：MUL_MAT 144、FA 24、NORM 49、MUL 49、ADD 217、GELU 24、CPY 49。
encoder FLOPs / 窗口 ≈ 24 × (4×2×1500×1024² + 2×2×1500×1024×4096 + 2×2×16×1500²×64)
= 24 × (12.6 + 25.2 + 9.2) GF ≈ **1.13 TFLOP**（large-v3-turbo L=32,state=1280 ≈ 2.26 TFLOP）。
权重体积：medium Q5_0 515 MB → 30 s 窗口内权重读一遍是带宽下界。

### 1.3 cross 图（`whisper_build_graph_cross`，每窗口 1 次）每 decoder 层

MUL_MAT 2（cross_attn_k_w、cross_attn_v_w，M=1500）+ SCALE 1 + ADD(b) 1 + CPY 2（→ kv_cross F16 view）。
total（medium L=24）：MUL_MAT 48、CPY 48、SCALE 24、ADD 24；FLOPs ≈ 24×2×2×1500×1024² = 0.30 TFLOP。

### 1.4 decoder（`whisper_build_graph_decoder`，每 token 步）每层

| op | 每层数量 | 说明 |
|---|---:|---|
| MUL_MAT | 8 | q,k,v,proj + cross_q,cross_proj + mlp_0,mlp_1；M=n_tokens（tg 时 M=1） |
| FLASH_ATTN_EXT | 2 | self-attn：mask KQ_mask_f16（causal，[n_kv,32pad,1] F16，broadcast heads）；cross-attn：mask=nullptr，K/V [64,1536,16] |
| NORM | 3 | attn_ln_0 / cross_attn_ln_0 / mlp_ln |
| MUL | 3 | ln scale |
| ADD | 13 | ln bias×3 + q_b,v_b,proj_b + cross_q_b,cross_proj_b + mlp0_b,mlp1_b + residual×3 |
| SCALE | 2 | Q、K 乘 KQscale（=MUL scalar） |
| GELU | 1 | |
| CPY | 2 | Kcur/Vcur → kv_self F16 view（带 offset） |

decoder 图外围（每步）：GET_ROWS 2（d_te/d_pe，F16/F32 表，I32 索引）+ ADD 1；CAST(KQ_mask→F16)
= CPY 1；末尾 NORM 1 + MUL 1 + ADD 1 + MUL_MAT 1（logits d_te × cur，51865×1024）。

总数（medium L=24，每步）：MUL_MAT 193、FA 48、NORM 73、MUL 73、ADD 313、SCALE 48、GELU 24、
CPY 48+1、GET_ROWS 2。每步 FLOPs ≈ 0.9 GFLOP（= 权重 456 M 参数 ×2），权重读 515 MB → 带宽受限；
若 NPU 有效带宽 ~20–30 GB/s → 20–30 ms/token 下界（33–50 tok/s）。

## 2. PR #34082 ggml-hexagon v69 `supports_op` 对照

v69 强制：`MM_SELECT=2`（FP16 HMX）、`FA_SELECT=2`、`LI_SELECT=1`；`CONV_2D/CONV_3D` HMX 内核
`opt_arch < 73` 禁用 → CPU；MBUF 动态/静态各 256 MiB；Android 单 session；HW info（实测 b01b1c26）：
`threads 6, hvx 4, hmx 1, vtcm 8 MB`。

| whisper op | v69 支持？ | 依据（htp-kparams.cpp） | 备注 |
|---|---|---|---|
| MUL_MAT（F16/F32 权重 + F32/F16 激活） | ✅ 原生 | check_types F32/F16；tiled F16 → HMX FP16；M=1 时走 HVX tiled（ne10%32==0） | 权重 F16 会被 repack tiling |
| MUL_MAT（量化权重 Q5_0 等） | ✅ 原生 | `htp_matmul_check_types` 列 Q5_0；`hmx-mm-f16-kernels.h` `dequantize_tiled_weight_to_fp16_task_q5_0`；实测 test-backend-ops q5_0 OK | 见 §3 |
| MUL_MAT（conv1: im2col F16，K=240） | ⚠️ 可能原生 | 非 tiled F16 + K%32!=0 → `htp_matmul_flat_k_pad` 非 batched 2D HMX 路径；若 VTCM/条件不满足回落 CPU | 计算量 0.74 GF，CPU ~30–100 ms 也还好 |
| MUL_MAT（conv2: im2col F16，K=3072） | ✅ 原生 | K%32==0，非 tiled F16 HMX eligible | 9.4 GF |
| FLASH_ATTN_EXT（encoder，无 mask，M=1500） | ✅ 原生 HMX | `htp_flash_attn_is_hmx_eligible`：M>1、DK=DV=64、K/V F16、G=1 tile-aligned | FA_SELECT=2 → FP16 HMX |
| FLASH_ATTN_EXT（decoder self，mask F16，M=1） | ✅ 原生 HVX | M=1、DK≤64、n_hvx=4<6 → s_cross=512；S=n_kv≤448<512 → 不走 HMX → HVX FA 路径（has_mask ✓） | 若 n_kv≥512 则 HMX |
| FLASH_ATTN_EXT（decoder cross，无 mask，M=1） | ✅ 原生 HMX | S=1536≥512 → HMX eligible；mask=null | |
| NORM（LayerNorm） | ✅ 原生 | `htp_kparams_solve_unary_node` + `unary-ops.c` HTP_OP_NORM norm-f32/f16 | |
| MUL / ADD / SCALE | ✅ 原生 | `htp_kparams_solve_binary_impl`（F32/F16、`ggml_can_repeat`、src1 连续行） | LN bias/scale 广播 OK |
| UNARY GELU | ✅ 原生 | unary-ops HTP_OP_UNARY_GELU | |
| IM2COL | ✅ 原生 | `htp_kparams_solve_im2col`：src1 F32 连续、dst F16/F32、VTCM 分块 | |
| CPY（含 F32→F16 cast，dst 为 view） | ⚠️ 看 shape | `htp_kparams_solve_cpy`（未逐行审；kv view 偏移/ stride 可能不满足 → 回落 CPU） | 每层 2 个 copy，量小 |
| GET_ROWS | ✅ 原生 | `htp_kparams_solve_repeat_get_rows`（F16/F32 表） | |
| CAST(KQ_mask→F16) = CPY | ✅/⚠️ | 同上 CPY，小张量 | |
| RESHAPE/VIEW/PERMUTE/TRANSPOSE | ✅ 空 op | `ggml_op_is_empty` 直接 true | |
| CONV_2D/CONV_3D | ❌ v69 CPU fallback | kparams L5065/5375 `opt_arch < 73` | **whisper 不用**（conv_1d→IM2COL+MUL_MAT） |

**结论**：Whisper 图的大头（encoder 6×MUL_MAT+FA/层、cross 2×MUL_MAT/层、decoder 8×MUL_MAT+2×FA/层）
全部走 HTP 原生（FP16 HMX / HVX）。即使 CPY-view / conv1 matmul 回 CPU，按 FLOPs 计 >99 % 在 HTP；
可能的 CPU 项只有：conv1 MUL_MAT（0.74 GF，~30–100 ms/窗口）、各层 KV 拷贝（encoder 每层 6 MB×2，
CPU memcpy 总计 ~300 MB ≈ 30–60 ms/窗口；decoder 每步 ~100 KB 可忽略）、GET_ROWS/CAST 微量。

## 3. 量化类型（Q5_0）

- PR v69 支持面（`htp-matmul-check-types`）：Q1_0、Q2_0、Q4_0、Q4_1、**Q5_0**、Q5_1、Q8_0、IQ4_NL、IQ4_XS、
  MXFP4、IQ2_XXS、NVFP4、Q4_K、Q5_K、Q6_K、Q3_K、Q2_K、F8_E4M3、F16、F32、BF16（Q5_0 是 tiled 格式，
  `HTP_TENSOR_TILE_SIZE_Q5_0=704`，`dequantize_tiled_weight_to_fp16_task_q5_0` 进 FP16 HMX）。
- 实测 `test-backend-ops -b HTP0 -o MUL_MAT`：2173/2173 通过；`type_a=q5_0` 56 个通过、7 个 `not supported`
  （被跳过的不支持 shape），说明 Q5_0 在 v69 上**可直接用**，不需要换量化。
- 但注意：Hearth 现有 `ggml-medium-q5_0.bin` / `ggml-large-v3-turbo-q5_0.bin` 是 whisper.cpp 的
  **legacy ggml `.bin` 格式（magic `lmgg`）**，不是 GGUF，且 whisper.cpp 的 ggml loader 只加载该格式；
  llama.cpp 的 ggml-hexagon 是 GGUF 栈。因此要么用 whisper.cpp `convert-h5-to-gguf` + quantize 重新产出
  GGUF（可选 Q5_0/Q5_K/Q4_0/Q8_0），要么在 whisper 侧集成后继续用本体重打包（新 ggml-hexagon 只接受 GGUF 权重
  布局——实际上 ggml tensor 布局与文件格式无关，集成进 whisper 后可直接加载 `.bin` 的模型张量）。
- 体积参考（medium 515 MB Q5_0 @515 MB）：Q4_0 ≈ 0.805× → ~415 MB；Q5_0 = Q5_0；
  Q5_K_M ≈ 0.92× → ~475 MB；Q6_K ≈ 1.08× → ~555 MB；Q8_0 ≈ 1.45× → ~750 MB；
  large-v3-turbo（548 MB Q5_0）：Q4_0 ~440 MB、Q5_K_M ~505 MB、Q8_0 ~800 MB。
- 若坚持 Q5_0：无需额外内核工作；若转 Q5_K/Q6_K/Q4_0/Q8_0：由 whisper.cpp 的 quantize（或 llama.cpp
  llama-quantize，若走 llama.cpp 树 runner）完成，0 代码改动，仅精度重测。

## 4. 集成到 whisper.cpp 的路径与工作量

关键事实：Hearth 的 whisper.cpp pin 的 ggml 0.9.2 **已带 ggml-hexagon**，但那是旧版：
- 只有 `ggml-hexagon.cpp`（3.8k 行）+ htp/{act,binary,matmul,rope,softmax,unary}-ops.c，无 htp-kparams/hmx/hmx-f16/hmx-w8a8；
- `supports_op` 只列：MUL_MAT、MUL_MAT_ID、MUL、ADD、SUB、ADD_ID、RMS_NORM、SOFT_MAX、UNARY、GLU、ROPE（**无 NORM/LayerNorm、无 FA、无 CPY、无 GET_ROWS、无 IM2COL**）；
- matmul 只支持 Q4_0/Q8_0/MXFP4/F16；CMake 只构建 `libggml-htp-v73/v75/v79/v81.so`（无 v69），`opt_arch<75` 时强制 ndev=1 但 `opt_arch=69` 会找不存在的 `libggml-htp-v69.so`；
- 无 `htp_utils/repack` 等，API 是旧 ggml 0.9.2。

PR #34082 的 ggml-hexagon 基于 ggml 1.2.0，host 源码 ~10 文件 + `htp/` 43 个 C 文件（HMX FP16/W8A8、
FA、kparams/lower/fusion/repack、conv/ssm/gdn 等），依赖 ggml 1.2 的 op/params/repack/backend API 与
`ggml-impl.h` 内部结构。把新 backend 回移到 ggml 0.9.2 等于同时回移几十个 op 内核 + kparams 框架 +
新 ggml 内部 API（不现实）。

### 方案与工作量（人日，单人，含测试）

| 档 | 方案 | 工作量 | 风险 | 说明 |
|---|---|---:|---|---|
| A | **等 PR 合并 → whisper.cpp 同步 ggml → 加 v69 构建行** | 0.5–1 天（同步后）+ 等待 | PR 未合并无 review（2026-12-16 最后更新）；whisper.cpp 上游同步 ggml 节奏不确定（数周–数月） | 合并后 whisper.cpp 只需把 `v69` 加进 `ggml/src/ggml-hexagon/CMakeLists.txt` 的 skel 列表并重打包（若 sync 后 backend 新代码包含 v69）；Hearth 需合入上游 whisper.cpp 新版本 + 重放 vk11 补丁（不确定） |
| B | **升级 Hearth whisper.cpp 的 ggml 到 llama.cpp ggml 1.2.0（含 PR v69）+ 重放 Hearth vk11 补丁** | 3–6 天（+1–3 天处理 vk11 Vulkan 补丁冲突） | 高：Hearth 的 Vulkan vk11 大改基于旧 ggml-vulkan，上游已大改；whisper.cpp 主体与 ggml 1.2 API 兼容性需修 | 收益最大（直接复用 whisper.cpp 全栈 + 现有模型加载/量化工具），但回归范围大 |
| C | **在 llama.cpp 树（已含 ggml 1.2 + hexagon + vulkan + cpu）里做最小 whisper 图 runner**：移植 whisper.cpp 的 conv/encoder/cross/decoder 图构建 + GGUF 权重加载/分词 | 3–5 天（POC 1–2 天） | 中：需要把 whisper 权重转 GGUF 或写 .bin loader、重写 tokenizer/解码循环（可从 whisper.cpp 抄 ~600 行） | 不碰 Hearth whisper.cpp pin；独立二进制/库先验证 NPU encoder/decoder 速度；若成功再考虑做 JNI 后端 |
| D | **给 whisper.cpp 旧 ggml-hexagon 手工补 v69+HMX+FA+NORM+CPY...** | 15–30+ 天 | 极高 | 等于重写 backend，不建议 |
| E | 只把 whisper.cpp 的 ggml-hexagon 构建成 v69 skel（旧 backend 无 HMX、无 FA、无 k-quant、无 LayerNorm） | 3–5 天 | 高且性能差 | 即使能跑，attention 走 MUL_MAT+SOFTMAX（旧 backend 支持）、LayerNorm 无内核必回落 CPU（每层 2×1500×1024 的 LN 在 CPU 每次 ~几 ms×24），大概率不如 C |

**推荐**：先做 **C 的 POC**（1–2 天：在 llama.cpp 树里把 whisper medium/ turbo 的 encoder 图跑在
HTP0 上，验证速度与数值）；同时跟踪 PR #34082 合并、合并后走 A。若 C 成功且速度显著，再评估把新
ggml/hexagon 合进 Hearth whisper（B）或作为可选 NPU 后端二进制（C 产品化 ~5–8 天，含 JNI/模型分发）。
短期不建议 B/D。

## 5. PR 限制对照

- **CONV_2D/3D CPU fallback**：whisper.cpp 不用 CONV_2D（`ggml_conv_1d_ph` → `GGML_OP_IM2COL` + `MUL_MAT`）
  ——所以该限制**不影响 Whisper**；IM2COL 有 HTP 内核。
- **单 session（Android v69）**：Whisper 单模型单 session 足够；encoder/cross/decoder 共用 HTP0。
  medium Q5_0 515 MB > MBUF 256 MiB：权重缓冲会分块映射（动态 map/unmap）或需调 `GGML_HEXAGON_MBUF`。
- **MBUF 256 MiB 默认**：v69 FastRPC mmap 大块会失败，PR 默认 cap 256 MiB；可 `GGML_HEXAGON_MBUF` 覆盖试试
  （实测 `llama-bench` 中看是否生效）。
- **FA mask 边界**：decoder self-attn 的 causal mask 是 F16 广播（mask_broadcast=ne2==1 → Htp FA 支持
  HTP_FA_FLAG_MASK_BCAST）；M=1 且 n_kv<512 时走 HVX FA（非 HMX），HVX FA 支持 mask；需要真机验证数值。
- **v69 HMX 忽略 per-column output scales**：PR 已把 MM/FA/LI 选择降到 2/2/1；FP16 HMX 不使用 w8a8 scale。
- **FP16 中间激活（OPLOWER=1 默认）**：注意力/残差可能数值敏感；精度回归需验证（可 `GGML_HEXAGON_OPLOWER=0`）。
- **head_dim=64、G=1**：medium 与 large-v3-turbo 都是 head_dim 64，满足 FA 的 DK/DV%8==0 与 HMX 条件。
