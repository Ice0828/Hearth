# Hearth personal fork — release notes

Cumulative changes since `v0.30.5-fork.1` (published 2026-12-09).

## About this build

Personal fork build for the owner's own device.

- Debug-signed QA artifact — **not** a signed store release.
- `arm64` only, `play` flavor only for the published asset; the `foss` flavor
  is built and verified locally but not published.
- Android 9 (API 28) and newer.
- Model downloads and cloud providers work in the `play` flavor; the `foss`
  flavor has no network permission.

## Upgrade notice: QA signing key changed

The QA signing key is now a single fork key used by both local and CI builds.
The previously published `v0.30.5-fork.1` APK was signed with a key that is
gone, so it cannot be updated in place:

- **Back up anything you care about and uninstall the old APK once.**
  Uninstalling clears app-private settings, caption history and downloaded
  models.
- After that uninstall, this and every later local/CI QA APK share one
  signature and upgrade each other normally.

## Upstream sync

- Merged `Sal7one/Hearth` main through `48167fb` (0.30.5).
- Screen live captions and screen translation.
- Batched cloud translation (1–8 texts per request).
- Game mode / console backlog documentation.
- README updates.

## Translation

- Google's free endpoint now retries with the `at` client when `gtx` returns
  HTTP 302 or 429.
- Whisper `Auto` now works with supported cloud caption translators that detect
  the source from the transcript (Google Cloud, Azure, DeepL, LibreTranslate and
  their keyless/free variants): translation setup no longer demands an explicit
  Whisper spoken language for those translators.
- Cloud auto-source requests are generated correctly: DeepL omits `source_lang`,
  LibreTranslate sends `source=auto`, and providers that detect the source when
  it is absent keep doing that. A translator's limited language-pair list is no
  longer mistaken for evidence of the caption's language.
- The cloud caption translation Auto-source guidance text was corrected to
  describe transcript-based detection instead of asking for a spoken language.

## Live captions reliability

- The capture queue budget now derives from the utterance window instead of a
  fixed value.
- Cohere / TranscribePsy utterance decode moved to a dedicated bounded worker:
  up to 16 s of backlog, oldest utterances dropped first, and the session is no
  longer killed by a slow decode.
- Dropped seconds, RTF and decode failures are surfaced in the metrics line.
- `SpeechSession.skip` keeps the timeline contiguous.
- Whisper live captions now commit on speech pauses instead of fixed windows:
  an energy VAD on 20 ms frames (configured default −45 dB, raised by an
  adaptive noise floor; see below) closes an utterance after a pause of 400 ms
  or more and decodes it whole, keeping 200 ms of audio on each side. Partial
  text stays a preview only (up to 6 s); committed text reaches history and
  translation exactly once through the new `takeCommittedFinal` API. A single
  utterance is force-committed at the 8 s maximum window (configurable 1–15 s)
  instead of growing until the 60 s pending-queue failure guard, which remains
  only as a decoder-stall guard.
- Whisper pause-commit VAD adapts to the background without letting speech
  move the threshold: the noise floor is calibrated from the opening ambient
  frames (up to 500 ms; if speech starts before 200 ms of evidence the
  conservative configured floor is kept), held steady while an utterance is
  open, and only raised by a sustained ≥1.5 s quiet stretch. The effective
  threshold is `max(configured, floor + 6 dB)` clamped to −50…−25 dB, so a
  quiet room stays at ≈−40 dB (item 98 baseline) and ≈−40 dB noise raises it to
  ≈−33 dB so pauses are still detected. A 0.5 dB / 200 ms onset look-back keeps
  soft leading speech in the utterance. Threshold calibration is logged once.
- Whisper's utterance window and pause duration are now tuned through the same
  「响应速度」 presets as the speech packages (Standard · 8 s windows / 0.4 s,
  Responsive · 2 s, Eager · 1.2 s, plus custom sliders) on Home, the floating
  overlay's CAPTIONS tab and the Whisper manage sheet; saving persists under the
  `whisper` profile and restarts only a selected Whisper session.
- Measured on the device (large-v3-turbo Q5_0, Hexagon NPU): the 64 s clip
  produces 16 segments (13 pause commits + 2 forced 8 s windows + tail) with
  WER 0.000 and about 0.5 s of queue latency; `sample_16k` is back to 4
  segments, WER 0.000; a 70 s continuous-speech clip with no pauses commits at
  every 8 s max window with no 60 s error and no false pauses; a −40 dB white
  noise clip still splits pauses (19 pause commits); constant −40 dB noise
  alone commits nothing.
- Whisper's live partial preview now trims or withholds a repetition loop
  (a repeated n-gram or character run) instead of flashing it in the overlay;
  committed utterances, their text and their decoder parameters are unchanged.

## Speech runtime

- Whisper Vulkan r5: flash-attention rewrite, pre-dequantised weights, decode
  batching, IM2COL, fused layer norm and a fixed-tile Q5_0/Q5_1 path for the
  Adreno 730.
- The Vulkan backend now guards buffer device address on the device entry point
  before enabling it, so older drivers fall back instead of crashing.
- Rebuilt the transcribe.cpp runtime (CPU and Vulkan) and all speech plugin
  runtimes for the new async decode ABI: qwen, nemotron and transcribepsy
  across 4 ABIs; transcribepsy Vulkan/OpenCL; OWSM/Audar.
- The Vulkan transcribepsy DSO grew from about 24.5 MB to 44.1 MB because the
  current `glslc` enables coopmat2/bf16 shader variants.
- Cohere Transcribe 2 gained a 2B Q5_K_M precision option, and the model list
  now labels CPU inference paths.

## Hexagon NPU

- Optional NPU runtimes for Whisper and Cohere Transcribe 2. Whisper's plugin
  reads the legacy ggml `.bin` directly; `auto` tries NPU, then Vulkan, then
  CPU, and names the backend it fell back to. Explicit `npu` / `vulkan` / `cpu`
  and the `HEARTH_WHISPER_ACCELERATION` environment variable override it.
  Cohere ships a separate NPU runtime, and the manifest declares
  `libcdsprpc.so` as optional so the DSP loader is reachable.
- Measured on the device (HTP0): Whisper medium Q5_0 on 8.6 s of audio took
  1.8 s against 16.5 s on Vulkan; Cohere nano on 15.6 s of audio took 2.8 s
  against 6.3 s on Vulkan and 3.0 s on CPU. Transcripts match the CPU/Vulkan
  output word for word.
- Both NPU lines now build one reproducible DSP skeleton per Hexagon HTP
  architecture: `libggml-htp-v69.so` (1,751,144 B, sha256 `0c12c30f…`), `v73`
  (2,049,992 B), `v75` (2,054,440 B), `v79` (2,050,472 B), `v81` (2,078,856 B)
  and `v85` (2,078,856 B). The pinned llama.cpp checkout and the generated stub
  directory are mapped with `-ffile-prefix-map`, so every skeleton carries no
  builder paths and both recipes produce identical files. At runtime
  `libggml-hexagon.so` detects the device's Hexagon HTP version and loads the
  matching `libggml-htp-v<arch>.so` from the same directory; all six are
  packaged in the APK. Only v69 has been device-verified so far (Redmi K60,
  Snapdragon 8 Gen 1 class); v73–v85 ship for newer Snapdragon HTP generations
  (8 Gen 2/3/Elite class) but are not device-tested in this build.
- Whisper Hexagon NPU and Cohere NPU now share one ggml-hexagon runtime
  (llama.cpp `fe27d4cb` with the transcribe compatibility, HTP prefix-map and
  session-release patches). The Cohere NPU adapter links the same staged
  `libggml*.so` files and the same `libggml-htp-v<arch>.so` DSP skeletons
  instead of compiling its own copies, so the process has a single Hexagon
  registry and a single HTP0 session. The shared HTP0 session stays open for the life of the
  Hearth process and is reused by every later Whisper or Cohere engine load;
  its 8 MB VTCM stays claimed while Hearth runs. Reloading or switching
  languages no longer fails with `ggml-hex: failed to open session` /
  `apps_dev_init ... File exists`, and `NpuHtpGuard` ownership now clears on
  every engine release (stop, pause, shutdown, cancelled load), so switching
  Whisper NPU ↔ Cohere NPU sequentially works. The app-level `NpuHtpGuard`
  stays as a safety net with actionable errors for overlapping loads, and a
  Whisper NPU start-up failure (for example `HTP0 failed to start session`) is
  reported in plain words instead of a raw error code.
- CPU and Vulkan speech runtimes are unchanged by the unification.

## UI

- Keyless free translators no longer show a "Manage …" button that did
  nothing.
- Whisper's speech acceleration now offers explicit
  `Automatic (NPU → Vulkan → CPU)`, `Hexagon NPU`, `Vulkan GPU` and `CPU`
  choices, and each choice maps to exactly that backend; a CPU saved under
  the old CPU/Vulkan list keeps the automatic chain.
- The model-library hardware filter gains a `Hexagon NPU` entry with its own
  hint, so cards whose runtime supports NPU (Whisper, Cohere Transcribe 2)
  can be filtered directly; Cohere Arabic still lists CPU/Vulkan only because
  its runtime has no NPU path.
- The speech-acceleration chips (`Automatic (NPU → Vulkan → CPU)`,
  `Hexagon NPU`, `Vulkan GPU`, `CPU`, …) now sit directly on each model card
  in the speech library, sharing the same per-engine preference as the
  「引擎调节」 sheet, so the choice no longer hides behind the manage sheet.
- Starting live captions no longer asks Single app vs Entire screen: on
  Android 14+ captions request whole-display capture like reading already
  does (the system choice cannot be remembered and device-audio capture needs
  audio from every app). The start screen also remembers the last
  Device audio / Microphone choice.
- Installed speech models now have a 「删除已安装模型」 action on their library
  card. After a confirmation that spells out the consequences, it deletes only
  Hearth's verified private copy (and the publisher receipt) and frees that
  storage, leaving the original imported or downloaded file untouched; the
  matching download record drops back to downloaded so it can be installed
  again, and the selection is cleared when the deleted model was current. The
  action is refused while live captions or reading is running.
- Installed speech models also have a 「导出已安装模型」 action on their library
  card. It saves the verified private copy to a file location chosen in the
  system picker: Whisper GGML models as the raw `.bin`, package and folder
  models as a ZIP (Hearth speech packages keep `hearth-speech.json` at the
  archive root, so they can be imported again on another device). Because it
  reads the installed copy, exporting still works after the original download
  or imported archive is gone.
- The spoken-language choice is remembered across speech model and engine
  switches: a new model keeps the current language when it accepts it,
  otherwise restores the last explicitly chosen language, and only then falls
  back to the model default or Auto. Auto, fixed-model placeholders and
  undetermined codes are never remembered as a choice.
- Translation setup now tells the user exactly what blocks it: the Home
  readiness line and its button distinguish a missing spoken language (the
  button becomes 「选择口语语言」 and opens the spoken-language picker directly)
  from a translator that is not installed, an unsupported language pair or an
  unsupported speech path. The 「设置翻译」 sheet on Home now holds the
  spoken/target language fields and the translator chooser in one place.
- While live captions are running, the live dictation language is visible on
  Home, in the caption controls toolbar and when compact captions expand:
  `Dictating in <language>` for an explicit choice, and `Detecting language…` /
  `Dictating in <language> · Auto` for Auto. `Change` opens the spoken-language
  picker directly.
- For Whisper with an explicit spoken-language choice, the first utterance is
  checked once against that choice without changing the decode language. When
  the confident result differs, the UI offers `Sounds like <language>` /
  `Switch to <language>`; accepting it saves the detected spoken language and
  restarts recognition. Auto keeps using Whisper's own detection, and the
  Whisper capability note now explains this check.

## Build and CI

- Unified QA keystore sourced from the `HEARTH_QA_KEYSTORE_BASE64` secret.
- Signer certificate assertion added so a QA APK signed with a different key is
  rejected.
- Fork releases are published from a tag push, and a tag build is isolated from
  branch-push cancellation.
- `verify-release.py` now fails when any shipped Hexagon library embeds a
  `/home/` or `/tmp/` path, and checks the staged runtime snapshots for every
  speech plugin.
- Delivery verification step now passes.
