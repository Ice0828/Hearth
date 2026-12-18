#!/usr/bin/env bash
# Host setup for the NPU spike (CPU only: downloads + cross-compile).
# Usage: setup_host.sh [workdir]
#   workdir defaults to /tmp/hearth-npu (large files never go into git).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-/tmp/hearth-npu}"
MODEL_URL="${MODEL_URL:-https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/whisper_small_quantized/releases/v0.69.0/whisper_small_quantized-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8gen1.zip}"
NDK="${ANDROID_NDK_HOME:-/home/cww/Android/Sdk/ndk/27.0.12077973}"
mkdir -p "$WORK"/{maven,model_extract,device/lib,device/model,device/assets,device/audio,build,results}
mkdir -p "$WORK/assets"

fetch() { # url out
  if [ ! -s "$2" ]; then
    timeout 300 curl -sL --retry 3 --max-time 280 -o "$2" "$1"
  fi
}

# 1. ONNX Runtime + QNN runtime from Maven Central (public, no login).
fetch https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/1.27.0/onnxruntime-android-qnn-1.27.0.aar \
      "$WORK/maven/ort-android-qnn-ms.aar"
fetch https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/2.51.0/qnn-runtime-2.51.0.aar \
      "$WORK/maven/qnn-runtime-2.51.0.aar"
rm -rf "$WORK/maven/ort_ms_x" "$WORK/maven/qnn251"
mkdir -p "$WORK/maven/ort_ms_x" "$WORK/maven/qnn251"
(cd "$WORK/maven/ort_ms_x" && unzip -oq ../ort-android-qnn-ms.aar)
(cd "$WORK/maven/qnn251" && unzip -oq ../qnn-runtime-2.51.0.aar)

# 2. AI Hub precompiled Whisper-Small-Quantized w8a16 for Snapdragon 8 Gen 1 (HTP v69).
#    NOTE: single-stream S3 downloads stall ~10MB; fetch_url.py uses parallel 4MB ranges.
if [ ! -s "$WORK/whisper-small-8gen1.zip" ]; then
  python3 "$HERE/fetch_url.py" "$MODEL_URL" "$WORK/whisper-small-8gen1.zip" 8
fi
rm -rf "$WORK/model_extract" && mkdir -p "$WORK/model_extract"
unzip -oq "$WORK/whisper-small-8gen1.zip" -d "$WORK/model_extract"
MDIR="$WORK/model_extract/whisper_small_quantized-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8gen1"

# 3. mel filterbank + detokenizer vocab (from thedevguy/whisper-htp-android, MIT).
for f in mel_filters.bin whisper_vocab.json; do
  fetch "https://raw.githubusercontent.com/thedevguy/whisper-htp-android/master/model-assets/$f" "$WORK/assets/$f"
done

# 4. Cross-compile CLI for arm64 Android.
bash "$HERE/build_cli.sh" "$WORK/maven/ort_ms_x/headers" "$WORK/build/npu_whisper_cli"

# 5. Stage device payload.
cp "$WORK/build/npu_whisper_cli" "$WORK/device/"
cp "$WORK/maven/ort_ms_x/jni/arm64-v8a/libonnxruntime.so" \
   "$WORK/maven/qnn251/jni/arm64-v8a/libQnnHtp.so" \
   "$WORK/maven/qnn251/jni/arm64-v8a/libQnnHtpV69Stub.so" \
   "$WORK/maven/qnn251/jni/arm64-v8a/libQnnHtpV69Skel.so" \
   "$WORK/maven/qnn251/jni/arm64-v8a/libQnnSystem.so" "$WORK/device/lib/"
cp "$WORK/assets/mel_filters.bin" "$WORK/assets/whisper_vocab.json" "$WORK/device/assets/"
cp "$MDIR/encoder_onnx/encoder.onnx" "$MDIR/encoder_onnx/encoder.bin" \
   "$MDIR/decoder_onnx/decoder.onnx" "$MDIR/decoder_onnx/decoder.bin" "$WORK/device/model/"
FIX="${FIXTURES_DIR:-/home/cww/orca/workspaces/Hearth/hearth-vulkan-2b/build/whisper-host-bench/fixtures}"
cp "$FIX"/{sample_16k,negation_trim,negation,jfk_trim}.wav "$WORK/device/audio/" 2>/dev/null || true
echo "staged in $WORK/device"
