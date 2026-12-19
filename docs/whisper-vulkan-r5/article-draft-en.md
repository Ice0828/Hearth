# Running Whisper on an Adreno 730 with Vulkan 1.1: from 34.6 s to 17.5 s (and how far OpenCL/NPU could go)

*Draft for r/LocalLLaMA / technical blog. Device: Redmi K60 (Snapdragon 8+ Gen 1, Adreno 730, Android 15, Vulkan 1.1.128). Host validation: RTX 4060 Laptop. All device runs used the same four English fixtures with greedy decoding.*

## Why this is interesting

Most llama.cpp / ggml Vulkan tuning assumes a desktop GPU: Vulkan 1.2+, cooperative matrix, subgroup size 32, 48 KB+ shared memory, and every Vulkan 1.2 entry point exported. A 2022 Android flagship is different: the Adreno 730 reports Vulkan 1.1.128, subgroup size 64, 32 KB shared memory, fp16 support, and no cooperative matrix or integer dot-product support.

Whisper medium Q5_0 (539 MB) is a good stress test. Before round 5, `sample_16k.wav` (14.07 s audio) took **34.87 s** (RTF 2.48): encoder 26.1 s (tiled flash attention ~12.0 s, Q5_0 matmuls ~15.7 s), decoder ~6.1 s, cross-attention graph 2.3 s, conv front-end 0.74 s.

Round 5 attacked the three dominant costs independently, then integrated them:

1. Rewrote tiled flash attention for Adreno occupancy limits.
2. Pre-dequantized Q5_0/Q5_1 weights once per matmul into a fixed-tile f16 kernel.
3. Collapsed decoder Vulkan submissions and fused small epilogues.

Integrated, the same device and fixtures run `sample_16k.wav` in **17.47 s (RTF 1.24), −49.9%**, with all four golden transcripts byte-for-byte identical. On `large-v3-turbo-q5_0`, the integrated runtime takes 27.89 s (RTF 1.98) versus 52.72 s (RTF 3.75) for the previous runtime.

## Vulkan 1.1 pitfalls

### Missing Vulkan 1.2 entry points (`vkResetQueryPool`)

With `GGML_VK_PERF_LOGGER=1`, the Adreno crashed immediately with SIGSEGV at address 0 in `vk::Device::resetQueryPool`. `vkResetQueryPool` is a Vulkan 1.2 core function; its dynamic dispatch pointer is null on a 1.1 driver, and upstream's perf logger calls it at the start of every graph.

The fix preserves the 1.2+ path: on `apiVersion < 1.2`, destroy and recreate the timestamp query pool (creating it implicitly resets queries); on 1.2+, keep `vkResetQueryPool`. Now the phone logs 34 per-graph timing blocks and per-op timings without crashing.

### No cooperative matrices, and gates that assume desktop

ggml's fast matmul paths expect cooperative matrix/coopmat2 and/or Vulkan 1.2; Adreno 730 has neither. Hearth's Vulkan 1.1 spike patch stack supplies fixed-tile Q5_0/Q5_1 kernels, GPU IM2COL, fused layer-norm multiply-add, and tiled flash attention. All device-specific branches are explicitly gated on `apiVersion`, `coopmat_support`, `coopmat2`, and `fp16`, leaving desktop coopmat2 paths untouched. We also kept `HEARTH_VK_FORCE_VK11=1` as a host hook to exercise the 1.1 branches on an RTX 4060.

### Register spills and shared-memory occupancy

Aggressive unrolling in the earlier tiled attention shader caused heavy register spills (Mesa reported 215:353 spills/fills, 7330 instructions). Capping unrolling removed the spills (0:0, 1792 instructions) and cut RTX host attention from 19.97 ms to 10.91 ms. More importantly for mobile, the v4 shader used ~23.4 KB of shared memory per 64-thread workgroup. With 32 KB total and a 64-thread Adreno wave, only one workgroup could reside per SP, and barriers filled the K/V tile loop. The result was ~18 GFLOPS despite an efficient-looking tiled algorithm.

## Round-5 changes and numbers

### Tiled flash attention rewrite (v5b)

The new shader keeps the same bindings and push-constant layout but remaps the work:

- Workgroup = 4 row groups × 64 threads = 256 threads, 8 rows per workgroup; each 64-thread group matches one Adreno wave and covers 2 rows at 32 keys/tile.
- Q uses 2 KB shared memory; K/V are read directly from global memory as `f16vec4` (L2 hits) with no shared staging or tile-loop barriers.
- Each column's QK dot splits across `D_SPLIT` lanes (8 for D=64/128, 4 for D=80) and reduces with `subgroupShuffleXor`.
- Per-thread column subsets run online softmax independently, merged at the end with rescaling.
- A `gl_SubgroupSize` fallback uses 2.5 KB shared memory on NVIDIA (subgroup 32); Adreno (subgroup 64) uses the pure shuffle path.
- Host trigger adds alignment/stride guards for safe indexing.

One encoder-shape dispatch (N=1500, KV=1536, D=64, H=16) dropped from **507.7 ms to 111.0 ms (4.57×)**; 24 layers go from 12.0 s to **2.66 s**. On RTX 4060 (subgroup 32, exercising the fallback), encoder attention dropped from 6.695 to 3.351 ms/call (2.00×). Against a CPU reference: max error ≤ 6.8e-7, L2 relative error ≤ 8.9e-7, cosine 1.00000000.

### Pre-dequantize Q5_0/Q5_1 once per matmul

A Q5_0 block is 22 bytes per 32 weights. In a 64×64 fixed tile over 1500 tokens, each block is unpacked once per token tile (24 times). The patch unpacks each weight matrix once into f16 scratch and runs a fixed 64×64 f16×f32→f16-accumulate kernel matching the Q5_0 fixed-tile geometry (64 threads, WM/WN=64).

What made this work was **not** the generic f16 kernel: that ran at 73.25 ms/op (42.9 GFLOPS), slower than Q5_0 fixed-tile (46.3 ms). A dedicated fixed-tile f16 kernel reached **31.9 ms (99 GFLOPS)**. The three encoder shapes went from 46.3/187.3/181.2 ms to 31.9/132.5/124.2 ms (−29% to −31.5%). Weighted across encoder + cross Q5_0 matmuls: **15.52 s → 10.75 s (−30.7%)**.

The path only triggers on Vulkan 1.1, non-coopmat, fp16 devices for Q5_0/Q5_1 with large batch shapes (≥64 rows/tokens, 64-aligned), leaving F16/Q4_0/Q8_0 and desktop coopmat2 alone. `HEARTH_VK_PREDEQUANT=0` opts out for same-binary A/B. Scratch is the existing `prealloc_x`: max 4096×1024×2 B = **8 MiB**. In forced-vk11 RTX simulation it was neutral to ~4% slower (desktop is not unpack-ALU bound) while clearly winning on the phone.

### Decoder dispatch convergence and epilogue fusion

The Vulkan 1.1 spike had disabled graph submission batching to avoid KGSL watchdog timeouts on large encoder matmuls, which over-affected the decoder: every steady decoder graph had 1112 nodes (824 non-empty) and issued **438 separate `vkQueueSubmit` calls** per step.

Round 5 classifies graphs by shape: if all matmul rows are ≤8 and no op exceeds 262144 elements, it is a small-ops graph. Decoder graphs get `nodes_per_submit = 128` (438 submits → **4 per graph**); encoder/cross keep per-node submission. It also fuses `MUL_MAT + ADD + SCALE` and `MUL_MAT + ADD + GELU` into the matvec epilogue. Non-empty dispatches per steady decoder graph fall from 824 to **390** (64.9% below the 1112 total nodes). No new buffers or weight copies.

Host forced-vk11 decoder graph GPU time dropped from 11.56 ms to 9.52 ms/graph (−17.7%). On-device submit count fell 99.1%. Combined with the new attention shader, perf logger shows 30 steady decoder graphs totaling **2.41 s** (median 80.1 ms) plus 0.19 s for the first decoder graph — about **2.60 s**, meeting the ≤3.0 s decode target.

### Integrated result on medium Q5_0

Four fixtures, integrated DSO (`sha256 b936330e…`) versus round-4 baseline (`0168d9b`):

| Fixture | Baseline batch / RTF | Round-5 batch / RTF | Change | Text |
|---|---:|---:|---:|---|
| sample_16k.wav | 34.87 s / 2.478 | **18.46 s / 1.312** (3-run median 17.47 s / 1.241) | −47.1% (−49.9% median) | exact |
| negation_trim.wav | 33.71 s / 4.582 | **16.29 s / 2.214** | −51.7% | exact |
| negation.wav | 33.56 s / 4.553 | **17.29 s / 2.346** | −48.5% | exact |
| jfk_trim.wav | 33.82 s / 3.087 | **17.22 s / 1.572** | −49.1% | exact |

All four transcripts matched the golden text byte-for-byte on device (including `years. 22,500` in the sample). The `sample_16k` 3-run median was 17.47 s with 1.01% batch spread (other repeats 17.43–17.47 s).

On-device perf logger breaks jfk down as: encoder graph 12.06 s, cross graph 1.56 s, batchd 0.19 s, 30 decoder graphs 2.41 s, load/conv 0.37 s; total GPU graph time 16.60 s. Per-op: big Q5_0 matmuls 10.66 s, all `FLASH_ATTN_EXT` calls 2.87 s.

On RTX 4060 with `HEARTH_VK_FORCE_VK11=1`, paired 3-run medians against baseline were **−33.9% to −41.4%** across the four fixtures with identical transcripts. The normal-path host benchmark also passed: Q5_0 single-op CPU-reference cosine 0.999991, L2 relative 0.00416, all transcripts matched.

## Large-v3-turbo supplement

Following the project's new direction (use large-v3-turbo instead of medium going forward), I ran `sample_16k.wav` with `ggml-large-v3-turbo-q5_0.bin` (574 MB, Q5_0):

- **Old runtime (`0168d9b`)**: 52.72 s, RTF 3.75.
- **Round-5 integrated runtime**: **27.89 s, RTF 1.98** (−47.1%), loadMs 4.81 s vs 4.83 s.
- Both produced: `Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years, 22,500 times longer than you.`

Medium Q5_0 remains this round's regression baseline for comparability; future rounds will use large-v3-turbo as the baseline model.

## OpenCL and NPU spikes

Both are **spike reports only — no runtime integration**.

**OpenCL 3.0 on Adreno 730.** The driver exposes `cl_khr_fp16`, subgroups, QCOM shuffle/dot8 and 32 KB local memory; shell `dlopen("libOpenCL.so")` works. Custom Q5_0 GEMM with half+half4 local tiling (128×128, 512 threads) reached **211.77 GFLOPS** for weighted encoder shapes (4.278 s for 144 ops) versus 67.17 GFLOPS (13.488 s) on the round-4 Vulkan fixed-tile path — **3.15×** (3.67× using the older headline 15.7 s/58 GFLOPS). Tiled f16 attention reached **47.17 GFLOPS** (195.4 ms/op) versus 18.43 GFLOPS (500.1 ms/op), **2.56×**. Both exceed the 1.5× threshold. But the target moved: after round 5, Vulkan's new FA shader is faster than the OpenCL FA spike (111 vs 195 ms/dispatch), while OpenCL GEMM (15.0 ms/op) is still ~2× faster than pre-dequantized fixed-f16 (31.9 ms). A real OpenCL migration means replacing the whole ggml backend (or cross-API dmabuf sharing), covering decoder matvec/conv/norm, and re-validating transcripts — a week-scale phase-2 evaluation, not a drop-in swap.

**Qualcomm NPU (HTP v69 via SNPE/QNN).** Using Qualcomm AI Hub's precompiled v69 w8a16 graphs with ONNX Runtime's QNN EP, logcat confirmed execution on the cDSP/HTP. Whisper-Small w8a16 measured **93 ms encoder**, 820 ms decoder, **1.18 s total (RTF 0.084)**, 4/4 fixtures correct (only `Mother Nature` → `mother nature`). Whisper-Medium w8a16 measured 241 ms encoder, 2.07 s decoder, 2.57 s total (RTF 0.183), but only 2/4: both negation clips hallucinated `[MORE MUTTERING]`/`[MORE MUMBLING]`. Latency is an order of magnitude beyond the GPU, but medium quantization quality needs validation and there is no production integration yet.

## Limitations

- Single-device phone measurements. Thermal state and storage affect model load; host RTX results are meaningful only when paired and forced to the same path.
- Pre-dequantized f16 trades unpacking for 2.9× more bytes and uses f16 accumulation. It only wins on Vulkan 1.1 / non-coopmat mobile paths; desktop coopmat2 is unaffected and forced-vk11 host simulation is neutral to slightly slower.
- The decoder batch-submit classifier is tuned for Whisper medium's ≤8-row matmul graphs. Large-v3-turbo passed end-to-end here, but larger models need re-checking.
- The NPU medium accuracy issue is unresolved; OpenCL covers only two kernels, not the decoder or transcript regression.
- Perf logger adds ~6% overhead when enabled, and per-op timestamps can be misleading with batched submits; graph totals and end-to-end batch time are the reliable metrics.

## Reproduction

The repo includes `scripts/whisper/bench/`:

- `device.sh` wraps the phone lock and timeouts, pushes staged runtime/model/fixtures, verifies golden transcripts, and writes JSON (`--dry-run`, `--runs 3`, `--perf-logger`).
- `compare.py` enforces the 3% regression gate on `batchMs`/`rtf`, flags >3% spread as a measurement failure, and fails on transcript mismatch.
- `host/run_host_bench.sh` owns the RTX protocol (stop model server, NVIDIA ICD only, timeout, restart on exit) and runs the before/after DSO comparison plus a CPU-reference Q5_0 kernel check.
- `docs/learning/` has six concept cards (quantization blocks, roofline, dispatch/barriers, tiling/spills, online softmax, fp16 error); `lab/` has four micro-experiments (naive vs tiled matmul, dispatch overhead, Q5_0 vs f16 streaming, copy bandwidth/roofline).

Build with `build-runtime.sh host` or `build-runtime.sh android` (applies the patch stack to a clean copy of pinned upstream), stage with `stage-runtime.py`, and run the commands in `docs/whisper-vulkan-r5/README.md`. Golden texts and the medium baseline JSON are in `scripts/whisper/baselines/`.
