# Hearth personal fork — release notes

Cumulative changes since `v0.30.5-fork.1` (published 2026-12-09).

## About this build

Personal fork build for the owner's own device.

- Debug-signed QA artifact — **not** a signed store release.
- `arm64-v8a` only, `play` flavor only.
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

## Live captions reliability

- The capture queue budget now derives from the utterance window instead of a
  fixed value.
- Cohere / TranscribePsy utterance decode moved to a dedicated bounded worker:
  up to 16 s of backlog, oldest utterances dropped first, and the session is no
  longer killed by a slow decode.
- Dropped seconds, RTF and decode failures are surfaced in the metrics line.
- `SpeechSession.skip` keeps the timeline contiguous.

## Runtime

- Rebuilt the transcribe.cpp runtime (CPU and Vulkan) and all speech plugin
  runtimes for the new async decode ABI: qwen, nemotron and transcribepsy
  across 4 ABIs; transcribepsy Vulkan/OpenCL; OWSM/Audar.
- The Vulkan transcribepsy DSO grew from about 24.5 MB to 44.1 MB because the
  current `glslc` enables coopmat2/bf16 shader variants.

## Build and CI

- Unified QA keystore sourced from the `HEARTH_QA_KEYSTORE_BASE64` secret.
- Signer certificate assertion added so a QA APK signed with a different key is
  rejected.
- Delivery verification step now passes.
