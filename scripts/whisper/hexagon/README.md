# Optional Hexagon Whisper runtime

`libhearth_whisper_hexagon.so` lets Hearth run Whisper on Qualcomm Hexagon HTP
NPUs (Snapdragon 8 Gen 1 / SM8450-class and later, Android arm64). The host
`libggml-hexagon.so` detects the device HTP architecture at runtime and loads the
matching DSP skeleton `libggml-htp-v<arch>.so` from its own directory. All HTP
architectures the pinned llama.cpp ggml-hexagon builds are shipped: `v69`, `v73`,
`v75`, `v79`, `v81` and `v85`. Only v69 has been device-verified so far (Redmi
K60 / SM8475); the newer skeletons are shipped for runtime auto-detect but are
not device-tested here.

The runtime is optional: `auto` falls back to the Vulkan runtime and then CPU
when the plugin or the matching DSP skeleton is missing, initialization fails,
or inference returns an error. The explicit `npu`, `vulkan` and `cpu` modes stay
available for tests and diagnostics.

## Components

- `common-jni/src/main/cpp/whisper/hexagon/whisper_hexagon_plugin.cpp` — mel,
  legacy whisper.cpp ggml `.bin` model loader, encoder/cross/decoder graph builders, greedy
  logit filters/sampling, and the versioned `hearth_whisper_hexagon_api_v1` table.
- `patches/0001-hexagon-fa-m1-hvx.patch` — selects HVX flash attention for M=1
  decoder steps (HMX pads M=1 to 64 rows) on top of llama.cpp PR #34082.
- `patches/0002-hexagon-release-session.patch` — adds the
  `ggml_backend_hexagon_release_session()` runtime API. It stays built for
  runtime compatibility, but the Whisper and Cohere adapters intentionally do
  not release HTP0 on engine destroy (item 111: releasing it makes the next
  fastrpc open fail with `apps_dev_init ... File exists` on the Redmi K60 app
  path). The shared session is held for the process lifetime.
- `scripts/speech/patches/ggml-1.2.0-transcribe-compat.patch` — transcribe.cpp's
  ggml 1.2.0 compatibility patch (backend registration filter and
  `device_uuid`), applied to the same llama.cpp tree.
- `scripts/speech/patches/ggml-hexagon-htp-prefix-map.patch` — keeps builder
  paths out of the HTP DSP skeleton.
- Staged files in `common-jni/src/main/jniLibs/arm64-v8a/`:
  `libhearth_whisper_hexagon.so`, `libggml.so`, `libggml-base.so`,
  `libggml-cpu.so`, `libggml-hexagon.so` (Android ELF64, 16 KiB aligned), and
  `libggml-htp-v{69,73,75,79,81,85}.so` (ELF32 Qualcomm DSP6 FastRPC skeletons,
  never linked by the Android linker; they must sit beside `libggml-hexagon.so`).
  The same `libggml*.so` family is linked by the Cohere NPU expansion DSO
  (`libhearth_transcribe_cpp_npu.so`) so the process has one ggml-hexagon
  registry and one HTP session; both plugins share the staged skeletons.
- `common-jni/src/main/assets/licenses/whisper-hexagon/runtime-build.json` —
  upstream revision, source-set digest, binary hashes, toolchain and selection.

## Rebuild

Prerequisites: Android NDK 27.0.12077973, a llama.cpp checkout at
`fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee` (PR #34082
`hexagon-v69-support`), and the Hexagon SDK 6.7.0.0 / tools 21.0.04 from the
Snapdragon Toolchain OCI image
`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
(amd64 manifest `sha256:89a351c9e41e5ee1e227a76e42f3f2f20f997fe63fad861cc4c167319a5a1d5c`).
The image can be unpacked into a rootfs directory without Docker; `bwrap` binds
it as `/` during the build.

```bash
export HEARTH_HEXAGON_ROOT=/path/to/hexagon-work
export LLAMA_SRC=/path/to/llama.cpp
export HEXAGON_ROOTFS=$HEARTH_HEXAGON_ROOT/rootfs
export ANDROID_NDK_HOME=/path/to/android-ndk-r27
scripts/whisper/hexagon/build-runtime.sh
scripts/whisper/hexagon/stage-runtime.py
```

`build-runtime.sh` builds every skeleton in `HTP_ARCHS` (default
`v69 v73 v75 v79 v81 v85`; override with `HEARTH_HTP_ARCHS`) plus
`ggml-hexagon` and the plugin. The pinned Hexagon SDK 6.7.0.0 rootfs provides
the qurt/toolchain libraries for all six architectures. Keep
`HEARTH_HTP_ARCHS` at the full list for shipped builds.

`stage-runtime.py` verifies the pinned llama.cpp commit, all six DSP ELF
machines and the Android ELF machines/page alignment/exports, strips the
Android libraries with the NDK `llvm-strip`, updates
`common-jni/src/main/jniLibs/SHA256SUMS`, and writes the provenance record with
each skeleton's size, SHA-256 and arch in `dspSkeletons` (the legacy
`dspSkeleton` key stays as the v69 entry). The build uses `android-28`,
`c++_shared`, and the Hexagon SDK flags `-march=armv8.7a+fp16+dotprod+i8mm` and
LTO; see `build-runtime.sh`.

## Runtime selection and test switch

`SttConfig.whisperAcceleration` / the engine config accept `auto`, `npu`,
`vulkan`, `cpu`. `auto` tries NPU (ARM64 plugin), then Vulkan, then CPU; a
failure during initialization or inference tears down the failed backend,
re-opens the verified model on the next backend and retries the same audio.

For tests, `HEARTH_WHISPER_ACCELERATION` (and on Android the
`debug.hearth.whisper_acceleration` system property) overrides the configured
value with `auto`, `npu`, `force-npu`, `vulkan`, `force-vulkan`, `cpu` or
`force-cpu`.

The plugin is loaded with `RTLD_LOCAL` and retained for process lifetime so
its `libggml*.so` / `libggml-htp-v<arch>.so` dependencies and HTP callbacks
stay alive; the Vulkan DSO keeps its own statically linked hidden GGML. The
Whisper plugin and the Cohere NPU expansion DSO link the same shared
`libggml*.so` family (one ggml-hexagon registry and one process-lifetime HTP
session), which
is created lazily and reused by later Whisper/Cohere engines. The adapters do
not call `ggml_backend_hexagon_release_session("HTP0")` on destroy; doing so
breaks the next fastrpc open in the same app process on Redmi K60 (item 111).
Both can be used in one process without soname or symbol clashes.
