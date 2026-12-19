# Hearth r5 NPU POC (item 96) — Whispers on Hexagon v69 via llama.cpp PR #34082

Date: 2026-12-19 (session)
Worker: Orca dispatched worker (`orca_session_id:89bfb825-1292-47dc-938c-9de092e0b304`)
Task: `task_6d5ad735674b` (dispatch `ctx_f4b49bd045a1`), coordinator `5995746c-209a-4f11-8ec9-97ff8b9c769a`
Device: `b01b1c26` — Xiaomi 23013RK75C, Android 15, Snapdragon 8 Gen 1 (SM8450-class, Hexagon v69)
Backend tree: `log2/llama.cpp` branch `hexagon-v69-support` @ `fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee` (PR #34082)
Toolchain: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` rootfs via bwrap + host NDK r27c + Hexagon SDK 6.7.0.0 / Tools 21.0.04
Runtime: `HTP0` session, `threads 6, hvx 4, hmx 1, vtcm 8 MB`, `vmem 3137380352`, burst power mode

## 1. Goal & result

Build a **minimal Whisper GGUF runner inside the llama.cpp PR #34082 tree** that reads the
Hearth Whisper models (`encoder.*` / `decoder.*` tensors), runs the conv + encoder +
cross-KV + decoder graphs on the **Hexagon v69 HTP backend** (mel and tokenizer on CPU),
and transcribes `sample_16k.wav` (16 kHz mono PCM, 225,151 samples = 14.072 s).

Result: **PASS** — both models transcribe the fixture with the exact expected text and the
identical 31-token greedy sequence on CPU and HTP, with end-to-end latency:

| Model (Q5_0) | HTP0 tuned (M=1 HVX patch) | HTP0 default PR tree | Device CPU (4 threads) |
|---|---|---|---|
| whisper-medium | **1,838.9 ms, RTF 0.131** | 3,059.4 ms, RTF 0.217 | 20,104.4 ms, RTF 1.429 |
| large-v3-turbo | **1,525.6 ms, RTF 0.108** | 1,639.8 ms, RTF 0.117 | 37,338.5 ms, RTF 2.653 |

Expected / actual text (both models, all backends; byte-identical):

```
Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years, 22,500 times longer than you.
```

Token IDs (31 tokens, identical for host CPU, device CPU, HTP default, HTP tuned, both models):

```
2188 818 385 3687 13 20277 818 385 8931 20159 13 286 600 668 510 337 670 1017 13 20 5218 924 11 5853 11 7526 1413 2854 813 291 13
```

Greedy mean log-prob: medium −0.128 (HTP tuned) / −0.126 (HTP default, CPU), turbo −0.040,
so whisper's temperature fallback (`logprob_thold = -1.0`) is never triggered; this is pure
greedy decoding, matching `whisper.cpp` defaults (`no_timestamps`, `suppress_blank`,
`suppress_nst`).

**Note on the "GGUF" input:** the two Hearth Whisper `.bin` files are actually whisper.cpp's
legacy ggml format (`GGML_FILE_MAGIC = 0x67676d6c`, magic bytes `lmgg`), not GGUF:
`ggml-medium-q5_0.bin` (539,212,467 B) has 947 tensors and `ggml-large-v3-turbo-q5_0.bin`
(574,041,195 B) has 587 tensors (F32 / F16 / Q5_0 only). A converter
(`docs/npu-gguf/poc/convert_whisper_bin_to_gguf.py`) wraps hparams, mel filterbank, raw token
strings and the tensor payloads verbatim into a GGUF v3 file so the runner loads a single
file through llama.cpp's `gguf` reader. Converted sizes: 539,229,824 B (medium) and
574,052,192 B (turbo).

## 2. Deliverables in the worktree (`docs/npu-gguf/poc/`)

- `convert_whisper_bin_to_gguf.py` — legacy ggml `.bin` → GGUF v3 (metadata + tensors, streaming).
- `whisper_poc.cpp` — minimal runner: WAV reader, whisper.cpp-identical log-mel (multi-threaded
  CPU), ggml graphs for conv / encoder / cross-KV / decoder, `ggml_backend_sched` over
  `{HTP0, CPU}`, greedy decoding with whisper.cpp logit filters, timing breakdown.
- `CMakeLists.txt`, `install_poc.sh`, `build_poc_android.sh` — copy the target into the
  llama.cpp tree (`examples/whisper-poc`) and cross-compile for Android/Hexagon via bwrap.
- `patches/0001-hexagon-fa-m1-hvx.patch` — 6-line **opt-in** backend tuning patch
  (`GGML_HEXAGON_FA_M1_HVX=1`): route `M=1` `FLASH_ATTN_EXT` to the HVX kernel instead of HMX.
  Default behavior unchanged; see §5.2.
- `run_poc_device.sh`, `compare_dumps.py`.
- `results/` — raw logs for HTP tuned/default, device CPU (medium/turbo), host CPU, and
  `consistency.txt` (cosine / rel-L2 / max-abs for `embd_enc` and prompt logits).
- `REPORT.md` — copy of this report.

No binaries, models, or generated build artifacts are committed.

## 3. Timing results (device b01b1c26, audio = 14.072 s)

All runs: `-dev HTP0 -t 4 -n 64 --warmup 1..2 --runs 2..3`; times exclude one-time model load
(`~215 ms` medium, `~232 ms` turbo), mel runs on the host CPU (4 threads), weights are Q5_0
natively (no conversion/w8a16), F16 KV caches. Best of 2–3 timed runs; run-to-run spread
≤ 9 ms (≤ 0.5%).

### 3.1 Primary — HTP0 with M=1 HVX patch (`GGML_HEXAGON_FA_M1_HVX=1`)

| Model | load ms | mel ms | conv ms | encoder ms | cross ms | enc total (conv+enc+cross) | decoder prefill ms | decoder ms | tokens | ms/token | decoder total ms | total ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium Q5_0 | 215.3 | 23.8 | 11.0 | 750.0 | 50.7 | **811.7** | 81.0 | 903.2 | 31 | **29.14** | 984.2 | **1,838.9** | **0.131** |
| large-v3-turbo Q5_0 | 232.3 | 21.7 | 14.2 | 1,216.6 | 12.3 | **1,243.1** | 16.8 | 229.0 | 31 | **7.39** | 245.9 | **1,525.6** | **0.108** |

Three-run means: medium 1,841.9 ms (runs 1838.9 / 1847.9 / 1838.9); turbo 1,529.4 ms
(1531.6 / 1525.6 / 1530.9). Prompt prefill is one 4-token batch (prefix tokens:
`<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` = 50258, 50259, 50359/50360,
50363/50364 for medium/turbo). Decoder `ms/token` excludes the one-time 4-token prefill;
`decoder total` = prefill + generated tokens (31 single-token steps feeding tokens 1..31 to
predict token 32 = `<|endoftext|>`).

### 3.2 Default PR #34082 tree (no patch; `GGML_HEXAGON_FA_SELECT=2` v69 default)

| Model | load ms | mel ms | conv ms | encoder ms | cross ms | enc total | prefill ms | decoder ms | ms/token | decoder total | total ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium Q5_0 | 236.2 | 46.9 | 11.5 | 768.6 | 50.5 | **830.6** | 81.0 | 2,073.2 | **66.88** | 2,154.3 | **3,059.4** | **0.217** |
| large-v3-turbo Q5_0 | 203.1 | 21.2 | 14.2 | 1,225.2 | 12.7 | **1,252.1** | 16.7 | 335.2 | **10.81** | 351.9 | **1,639.8** | **0.117** |

Encoder is unchanged by the patch (M=1500 still uses HMX); only the M=1 decoder steps change
(medium decoder 66.88 → 29.14 ms/token, turbo 10.81 → 7.39 ms/token).

### 3.3 Device CPU baseline (`-dev CPU -t 4`, same runner/weights)

| Model | mel ms | conv ms | encoder ms | cross ms | enc total | prefill ms | decoder ms | ms/token | total ms | RTF | HTP tuned speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium Q5_0 | 23.5 | 305.1 | 15,472.2 | 2,229.6 | 18,006.9 | 114.4 | 1,930.4 | 62.27 | **20,104.4** | **1.429** | **10.9×** |
| large-v3-turbo Q5_0 | 56.2 | 559.0 | 35,079.7 | 602.1 | 36,240.8 | 54.1 | 964.2 | 31.10 | **37,338.5** | **2.653** | **24.5×** |

(Earlier device-CPU runs measured 18,963.8 ms / RTF 1.348 medium and 33,041.3 ms / RTF 2.348
turbo — the phone throttles across long CPU runs. Host x86_64 CPU reference, 8 threads:
medium 4,917.7 ms / RTF 0.349; turbo 8,164.9 ms / RTF 0.580; used for numeric cross-checks.)

## 4. Comparisons

| Baseline | Medium Q5_0 (HTP tuned) | large-v3-turbo Q5_0 (HTP tuned) |
|---|---|---|
| Vulkan r5 (`22.80 s`, RTF `1.62`; integrated value TBD) | **12.40× faster**, RTF 1.62 → 0.131 (12.4×) | **14.95× faster**, RTF 1.62 → 0.108 (15.0×) |
| Item 94 QNN Medium w8a16 (`2.57 s`) | **1.40× faster** (0.716× latency) with native Q5_0, no w8a16 conversion | 1.68× faster (different model, turbo vs medium; informational) |
| Item 95 extrapolation (medium 1.2–2.2 s, turbo 1.0–1.7 s) | **1.839 s — inside range** | **1.526 s — inside range** |
| Device CPU (same runner, 4 threads) | 10.9× faster (20.10 s → 1.84 s) | 24.5× faster (37.34 s → 1.53 s) |
| Default PR #34082 tree (no patch) | 1.66× faster (3.059 s → 1.839 s) | 1.07× faster (1.640 s → 1.526 s) |

- The turbo model has only **4 decoder layers** (vs 24 for medium), so its encoder dominates
  (1,243 ms of 1,526 ms) while medium is decoder-heavy (984 ms of 1,839 ms).
- Decoder per-token bandwidth estimate: medium reads ≈ 243 MB Q5_0 decoder weights + 147 MB
  F16 cross-KV cache + 36.5 MB Q5_0 logits matrix ≈ 427 MB/token → ≈ 14.7 GB/s effective at
  29.14 ms/tok; turbo ≈ 63 MB + 31 MB + 46 MB ≈ 140 MB/token → ≈ 18.9 GB/s at 7.39 ms/tok.
  Decoder is close to the HTP bandwidth wall; cross-KV is the largest reducible item
  (Q8_0 cross-KV would roughly halve 147 MB).
- Encoder uses HMX FP16 for both MUL_MAT (Q5_0 weights) and attention; medium encoder core
  750 ms for 24 layers, turbo 1,217 ms for 32 layers at 1280 hidden.

## 5. Consistency vs CPU / whisper.cpp

- **Output text / tokens**: exact expected text and identical 31-token token-ID sequence for
  both models across host x86 CPU, device ARM CPU, HTP default, and HTP tuned
  (`results/consistency.txt`, `results/*.log`). This is a strict end-to-end consistency check
  against the whisper.cpp greedy reference behavior.
- **Numeric (encoder output `embd_enc` and prompt logits `logits0`, float32 dumps):**

| Pair | Model | embd_enc cos / rel-L2 | logits0 cos / rel-L2 | top-1 (top-5) |
|---|---|---|---|---|
| host CPU vs device CPU | medium | 0.999881 / 0.01545 | 0.999990 / 0.00951 | match (match) |
| host CPU vs HTP | medium | 0.998970 / 0.04537 | 0.999499 / 0.09878 | match (match) |
| device CPU vs HTP | medium | 0.999015 / 0.04437 | 0.999524 / 0.09126 | match (match) |
| host CPU vs device CPU | turbo | 0.996207 / 0.08711 | 0.999973 / 0.00812 | match |
| host CPU vs HTP | turbo | 0.976226 / 0.21808 | 0.999891 / 0.02069 | match (match) |
| device CPU vs HTP | turbo | 0.976130 / 0.21850 | 0.999879 / 0.02373 | match (match) |

  Top-1 argmax is identical everywhere; for the prompt step the HTP top-5 token IDs and order
  match CPU exactly (values within 0.55 medium / 0.34 turbo). Turbo encoder-activation error
  is larger (22% rel-L2 over 32 layers, expected from FP16 HMX accumulation vs F32 CPU)
  but logits cosine is 0.99988 and greedy tokens are 100% identical. The mel frontend is a
  direct port of whisper.cpp and is computed on the host CPU only.

## 6. Design & implementation notes

- **Graph math** follows whisper.cpp exactly (conv1 k3/s1/p1 + bias + GELU → conv2 k3/s2/p1 +
  bias + GELU; pre-LN encoder blocks; precomputed cross K/V for decoder layers; self-attn +
  cross-attn + MLP decoder; final LN + `token_embedding` projection).
- **Scale folding**: whisper prescales q/k by `head_dim^-0.25` and uses FA scale
  `head_dim^-0.25`; we leave q/k unscaled and set FA scale `head_dim^-0.5 = 0.125`, which is
  exact in fp16 (HMX casts scale to `__fp16`). This removes all `SCALE` nodes.
- **Scheduler**: one persistent HTP session; weights allocated via
  `ggml_backend_alloc_ctx_tensors_from_buft` (multi-buffer split works: 539 MB / 574 MB
  weights loaded, ~215–232 ms model load) with `WEIGHTS` usage; KV caches, mel input and
  encoder hand-off buffers are preallocated on the same backend and written in-graph via
  `CPY` into F16/2D views. `ggml_backend_sched` with `{HTP0, CPU}` placed **all** compute
  buffers on HTP0 (e.g. medium encoder 43 MB, decoder step 0.2 MB, CPU 0.0 MB).
- **Q5_0 embedding lookup**: HTP `GET_ROWS` does not support Q5_0 tables, so the runner keeps
  a CPU-resident Q5_0 copy of `decoder.token_embedding.weight` (36.5 MB medium / 45.6 MB
  turbo) for `GET_ROWS`; logits still use the HTP-tiled Q5_0 weight via `MUL_MAT`.
- **KV caches**: self KV `[n_state, n_layer*PAD(n_text_ctx,256)=512]` F16; cross KV
  `[n_state, n_layer*1500]` F16; encoder self-attn reuses a single `kv_pad` `[n_state,1500]`
  F16 per layer (writes + FA reads happen in the same graph; exact 1500 length, no padded
  keys — note the vendored whisper.cpp pads FA K/V to 1536, we use exact 1500).
- **Warm-up / repacking**: first compute of each graph triggers runtime weight repacking
  (`opt_rt_repack=1`) and scheduler allocation; warm-up vs steady-state difference was only
  ~30–60 ms total (e.g. medium first run 3,080 ms vs steady 3,059 ms; turbo 1,690 vs 1,636),
  so warm-up is excluded from reported timings.
- **Graph structure reuse**: decoder prompt (4 tokens) and step (1 token) use separate
  schedulers, each reserved with maximal KV length 512 but small M (4 / 1), avoiding a
  448-token worst-case 93 MB logits reservation and avoiding per-step gallocr reallocation;
  the mask input is always present (all-zero for single-token steps) to keep node/leaf counts
  stable. F16 causal mask is filled directly on host (no F32→F16 cast node).
- **Errors**: all graph/scheduler/compute failures abort with actual status; no silent empty
  success. Runner supports `-dev CPU` for exact same graph on CPU validation.

## 7. Pitfalls / findings (for upstream PR #34082 and Hearth)

1. **Legacy model format**: Hearth's Whisper fixture files are whisper.cpp ggml `.bin`, not
   GGUF. Converter is small (extra special tokens synthesized by id, raw token bytes stored).
   A one-token length-0 vocab entry exists (id 50256) and must be tolerated.
2. **HMX `M=1` FA padding**: HMX FA path pads `M=1` query rows to a 64-row tile. For
   cross-attention over 1500 frames this costs ~1.5 ms/layer vs ~0.5 ms/layer on HVX; forcing
   HVX for M=1 cuts decoder from 66.9 → 29.1 ms/tok (medium, 2.30×) and 10.8 → 7.4 ms/tok
   (turbo). Global `GGML_HEXAGON_FA_SELECT=1` is not usable because it destroys the encoder
   (768 ms → 19,233 ms, 25× slower), so selection must be per-op/shape. Patch
   `patches/0001-hexagon-fa-m1-hvx.patch` adds opt-in `GGML_HEXAGON_FA_M1_HVX=1`; upstream
   could enable this heuristic directly for small-DK M=1 or expose it as a config option.
3. **Q5_0 GET_ROWS** unsupported on HTP → CPU copy needed (see §6); adding Q5_0 GET_ROWS to
   HTP would remove the 36–46 MB host copy and the tiny CPU↔HTP embedding copy per token.
4. **FA result layout & mask**: llama.cpp 1.2 `FLASH_ATTN_EXT` returns `{DV, n_head, n_q,
   ne3}`, the same layout as the vendored whisper.cpp ggml (`{v->ne[0], q->ne[2], q->ne[1],
   q->ne[3]}`), so `ggml_reshape_2d(cur, n_state, n_tokens)` is valid in both. Decoder
   self-attention uses an F16 mask `[n_kv, n_tokens, 1]` filled on host; encoder and cross
   attention pass no mask and use exact 1500 keys (vendored whisper.cpp pads encoder K/V to
   `GGML_PAD(n_audio_ctx, 256) = 1536`), and HTP v69 handles S=1500 directly.
5. **Kernel coverage**: conv1 IM2COL+MUL_MAT (K=240 pads to 256), conv2 F16×F16 MUL_MAT,
   F16→F16 CPY into KV views, norms, binary ops, GELU, HMX/HVX FA, Q5_0 MUL_MAT all ran on
   HTP; no fallback compute buffers on CPU except the tiny embedding GET_ROWS.
6. **Turbo timings**: turbo is not slower than medium end-to-end on HTP despite larger
   encoder, because its decoder has only 4 layers (7.39 ms/tok vs 29.14 ms/tok). Medium is
   decoder-bandwidth-bound.
7. **Multi-buffer weight mapping**: 574 MB Q5_0 weights + 66 MB KV/embd fit comfortably
   (vmem 3.14 GB), split across 256 MB-class buffers transparently; no OOM/0x80000406.

## 8. Reproducible commands

```bash
# 0) inputs (pre-existing, kept):
#    /home/cww/Downloads/ggml-medium-q5_0.bin           (539212467 B)
#    /home/cww/Downloads/ggml-large-v3-turbo-q5_0.bin   (574041195 B)
#    fixture: sample_16k.wav (225151 samples, 16 kHz mono PCM16)
#    llama.cpp PR #34082 tree at /home/cww/Downloads/npu-gguf/src/llama.cpp
#    (git clone https://github.com/log2/llama.cpp -b hexagon-v69-support; HEAD fe27d4c)

# 1) toolchain rootfs (already extracted; ~7.1 GB)
bash docs/npu-gguf/scripts/extract_toolchain.sh /home/cww/Downloads/npu-gguf

# 2) convert legacy whisper ggml .bin -> GGUF v3
mkdir -p /home/cww/Downloads/npu-gguf/models-gguf
python3 docs/npu-gguf/poc/convert_whisper_bin_to_gguf.py \
  /home/cww/Downloads/ggml-medium-q5_0.bin \
  /home/cww/Downloads/npu-gguf/models-gguf/whisper-medium-q5_0.gguf
python3 docs/npu-gguf/poc/convert_whisper_bin_to_gguf.py \
  /home/cww/Downloads/ggml-large-v3-turbo-q5_0.bin \
  /home/cww/Downloads/npu-gguf/models-gguf/whisper-large-v3-turbo-q5_0.gguf

# 3) optional host CPU build/validation (same source, no Hexagon)
docs/npu-gguf/poc/install_poc.sh
cmake -S /home/cww/Downloads/npu-gguf/src/llama.cpp -B /home/cww/Downloads/npu-gguf/build-host \
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_HEXAGON=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF
cmake --build /home/cww/Downloads/npu-gguf/build-host --target whisper-poc -j 8
LD_LIBRARY_PATH=/home/cww/Downloads/npu-gguf/build-host/bin \
  /home/cww/Downloads/npu-gguf/build-host/bin/whisper-poc \
  -m /home/cww/Downloads/npu-gguf/models-gguf/whisper-medium-q5_0.gguf \
  -f /home/cww/orca/workspaces/Hearth/hearth-vulkan-2b/build/whisper-host-bench/fixtures/sample_16k.wav -dev CPU -t 8 -n 64 --warmup 0 --runs 1 --dump /tmp/poc-dumps/host-cpu-med

# 4) Android/Hexagon cross-build (installs whisper-poc into tree, applies M=1 HVX patch)
bash docs/npu-gguf/poc/build_poc_android.sh
#    -> /home/cww/Downloads/npu-gguf/pkg-poc-android/{whisper-poc,lib/*.so}

# 5) device push + runs (all adb under flock; device dir cleaned afterwards)
POC=/data/local/tmp/hearth-r5-npu-poc
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell "mkdir -p $POC/lib $POC/models $POC/audio"
flock /tmp/hearth-phone.lock adb -s b01b1c26 push /home/cww/Downloads/npu-gguf/pkg-poc-android/whisper-poc $POC/
flock /tmp/hearth-phone.lock adb -s b01b1c26 push /home/cww/Downloads/npu-gguf/pkg-poc-android/lib/. $POC/lib/
flock /tmp/hearth-phone.lock adb -s b01b1c26 push docs/npu-gguf/poc/run_poc_device.sh $POC/
flock /tmp/hearth-phone.lock adb -s b01b1c26 push /home/cww/Downloads/npu-gguf/models-gguf/. $POC/models/
flock /tmp/hearth-phone.lock adb -s b01b1c26 push /home/cww/orca/workspaces/Hearth/hearth-vulkan-2b/build/whisper-host-bench/fixtures/sample_16k.wav $POC/audio/

# primary tuned runs
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell "cd $POC && GGML_HEXAGON_FA_M1_HVX=1 sh run_poc_device.sh ./whisper-poc \
  -m models/whisper-medium-q5_0.gguf -f audio/sample_16k.wav -dev HTP0 -t 4 -n 64 --warmup 2 --runs 3 --sched-info"
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell "cd $POC && GGML_HEXAGON_FA_M1_HVX=1 sh run_poc_device.sh ./whisper-poc \
  -m models/whisper-large-v3-turbo-q5_0.gguf -f audio/sample_16k.wav -dev HTP0 -t 4 -n 64 --warmup 2 --runs 3 --sched-info"
# default tree (omit GGML_HEXAGON_FA_M1_HVX=1) / CPU baseline use -dev CPU
# consistency dumps: add --dump out/<tag>, pull *.embd_enc.f32 / *.logits0.f32 and run
python3 docs/npu-gguf/poc/compare_dumps.py /tmp/poc-dumps/host-cpu-med /tmp/poc-dumps/dev-cpu-med /tmp/poc-dumps/htp-med

# cleanup
flock /tmp/hearth-phone.lock adb -s b01b1c26 shell "rm -rf $POC"
```

## 9. Constraints & cleanup

- No push/PR; no system installs; no Gradle/common-jni/`scripts/whisper/**` changes; no edits
  to `hearth-vulkan-2b` / `hearth-vk11-spike` (fixture read only). All adb commands used
  `flock /tmp/hearth-phone.lock` and `timeout`. No subagents/helpers.
- Kept `/home/cww/Downloads/ggml-medium-q5_0.bin` and `ggml-large-v3-turbo-q5_0.bin`.
- Device dir `/data/local/tmp/hearth-r5-npu-poc/` removed and verified absent.
- Large host scratch dirs (`rootfs`, `oci`, `models-gguf`, `build-host`, `build-android-poc`,
  `pkg-poc-android`) removed after collecting results; item 95 artifacts (`artifacts/`,
  `pkg-android/`) and its `src/llama.cpp` checkout left in place.
- Local commit in `~/orca/workspaces/Hearth/hearth-r5-npu-gguf` on branch
  `Ice0828/hearth-r5-npu-gguf`, touching only `docs/npu-gguf/poc/**` (source, scripts,
  patch, results, report).

## 10. Retrospective card

| Item | Notes |
|---|---|
| **Outcome** | Success: minimal Whisper runner reads converted Hearth Whisper models and runs full conv+encoder+cross+decoder on HTP0 v69 with exact expected transcript for medium and large-v3-turbo. Medium 1.839 s (RTF 0.131), turbo 1.526 s (RTF 0.108), both inside item 95 extrapolation, medium 1.40× faster than item 94 QNN 2.57 s, 12.4–15.0× faster than Vulkan r5 22.80 s / RTF 1.62. |
| **What went well** | CPU-first build validated graph math in minutes (exact text on first run); all compute graphs stayed on HTP0 via `ggml_backend_sched`; persistent KV/embd buffers avoided round trips; converter + single-file GGUF made model loading clean (~0.2 s); speed debugging quickly isolated the M=1 HMX FA padding via `FA_SELECT=1` experiment and a targeted opt-in patch. |
| **What went badly / friction** | Input files are legacy ggml `.bin` not GGUF (extra converter + Python parsing of 947/587 tensors); empty-string token vector element broke first converter attempt; Q5_0 GET_ROWS unsupported on HTP forced a CPU token-embedding copy; HMX M=1 padding made default-tree medium decoder 2.3× slower than necessary; device CPU thermal variance (medium 19.0–20.1 s, turbo 33.0–37.3 s) makes CPU baselines noisy. |
| **Surprises** | Turbo decoder has 4 layers → 7.4 ms/token vs 29.1 ms/token medium, so turbo is faster end-to-end despite 2.6× larger encoder; first-run runtime repacking overhead is only ~30–60 ms; encoder in the default tree is already close to HMX throughput (~1.5 TFLOP/s effective); exact 1500-frame FA works without padding. |
| **Risks / not done** | POC only: single 30 s window, fixed English/transcribe/no-timestamps prompt, greedy only, 16-bit mono 16 kHz PCM, no timestamps/language detection, no WER suite beyond fixture text/token equality, backend patch not upstreamed, conversion from legacy `.bin` required, Q5_0 GET_ROWS / cross-KV quantization not addressed. |
| **Next steps (if productized)** | 1) Propose M=1 FA→HVX heuristic (or option) to PR #34082; 2) evaluate Q8_0 cross-KV (~halve 147 MB/token medium) and HTP Q5_0 GET_ROWS; 3) multi-window/chunking + language auto-detect + timestamps parity with whisper.cpp; 4) WER/consistency regression on `negation*.wav`, `jfk_trim.wav` and more; 5) Hearth integration path: either sync whisper.cpp + v69 skel (option A) or expose this runner as optional `libhearth-whisper-hexagon.so` (option C), keeping model import/GGUF conversion explicit; 6) check `ggml-hexagon` timebox: this POC used <1 day of the 2-day box. |
