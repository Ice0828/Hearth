#!/usr/bin/env bash
# Builds the real pinned Cohere/Fun-ASR/Voxtral native runtime, never model weights.
# Usage: build-expansion-runtimes.sh [android|host] [cpu|vulkan|npu]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${HEARTH_SPEECH_EXPANSION_BUILD_DIR:-$REPO/build/speech-expansion}"
PLATFORM="${1:-android}"
COMPUTE="${2:-cpu}"
case "$PLATFORM" in android|host) ;; *) echo 'Expected android or host' >&2; exit 2;; esac
case "$COMPUTE" in cpu|vulkan|npu) ;; *) echo 'Expected cpu, vulkan or npu' >&2; exit 2;; esac
if [ "$PLATFORM" != android ] && [ "$COMPUTE" != cpu ]; then echo 'Vulkan and NPU publication are Android ARM64 only' >&2; exit 2; fi
PIN="$(sed -n 's/^#define HEARTH_TRANSCRIBE_CPP_REVISION "\(.*\)"/\1/p' "$REPO/common-jni/src/main/cpp/speech/expansion/versions.h")"
SOURCE="${HEARTH_TRANSCRIBE_SOURCE:-$WORK/src/transcribe.cpp}"
LLAMA_SRC="${HEARTH_LLAMA_SOURCE:-${LLAMA_SRC:-$WORK/src/llama.cpp}}"
HEXAGON_OUT="${HEARTH_HEXAGON_OUT:-${HEARTH_HEXAGON_ROOT:-$REPO/build/whisper-hexagon-toolchain}/out}"
HTP_ARCHS=(v69 v73 v75 v79 v81 v85)
if [ ! -d "$SOURCE/.git" ]; then git clone --filter=blob:none --no-checkout https://github.com/handy-computer/transcribe.cpp.git "$SOURCE"; fi
if ! git -C "$SOURCE" cat-file -e "$PIN^{commit}"; then git -C "$SOURCE" fetch --depth 1 origin "$PIN"; fi
git -C "$SOURCE" checkout --detach "$PIN"
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$PIN"
test -z "$(git -C "$SOURCE" status --porcelain --untracked-files=no)"
# The Vulkan shader patch applies to files compiled directly from the pinned
# checkout. Keep that checkout clean at rest for staging/verification checks by
# restoring it after the build (including on failure).
SHADERS_PATCHED=0
restore_shaders() {
  if [ "$SHADERS_PATCHED" = 1 ]; then
    git -C "$SOURCE" checkout -- ggml/src/ggml-vulkan/vulkan-shaders
    SHADERS_PATCHED=0
  fi
}
trap restore_shaders EXIT
OUTPUT="$WORK/$PLATFORM-$COMPUTE"
mkdir -p "$WORK/project" "$OUTPUT/lib"
if [ "$COMPUTE" = npu ]; then
  # Expansion-only project recipe: legacy speech and GPU runtimes pin the
  # shared top-level transcribe-cpp.cmake, so NPU settings stay here.
  cp "$REPO/scripts/speech/expansion/npu-project.cmake" "$WORK/project/CMakeLists.txt"
else
  cp "$REPO/scripts/speech/transcribe-cpp.cmake" "$WORK/project/CMakeLists.txt"
fi
python3 "$REPO/scripts/speech/expansion-runtime-sources.py" > "$OUTPUT/build-sources.pending.json"
USED_SOURCE="$SOURCE"
if [ "$COMPUTE" = npu ]; then
  USED_SOURCE="$WORK/src/transcribe-1.2.0"
  # The NPU adapter links the unified shared ggml staged by the whisper-hexagon
  # build; the transcribe tree's vendored ggml is neither replaced nor built.
  test -d "$HEXAGON_OUT/lib" || { echo "Missing unified ggml staging dir: $HEXAGON_OUT/lib" >&2; exit 2; }
  test -f "$HEXAGON_OUT/lib/libggml.so" && test -f "$HEXAGON_OUT/lib/libggml-base.so" \
    && test -f "$HEXAGON_OUT/lib/libggml-cpu.so" && test -f "$HEXAGON_OUT/lib/libggml-hexagon.so" || {
      echo "Missing staged unified ggml binaries in $HEXAGON_OUT/lib; run scripts/whisper/hexagon/build-runtime.sh first" >&2; exit 2; }
  for arch in "${HTP_ARCHS[@]}"; do
    test -f "$HEXAGON_OUT/lib/libggml-htp-$arch.so" || {
      echo "Missing staged HTP skeleton $HEXAGON_OUT/lib/libggml-htp-$arch.so; run scripts/whisper/hexagon/build-runtime.sh first" >&2; exit 2; }
  done
  test -d "$LLAMA_SRC/ggml/include" || { echo "Missing llama.cpp ggml include dir: $LLAMA_SRC/ggml/include" >&2; exit 2; }
  python3 "$REPO/scripts/speech/prepare-ggml-1.2.0.py" --source "$SOURCE" --dest "$USED_SOURCE"     --llama "$LLAMA_SRC" --patches "$REPO/scripts/speech/patches" --external-ggml
  : "${HEXAGON_SDK_ROOT:?HEXAGON_SDK_ROOT must point at the Hexagon SDK for NPU builds}"
  : "${HEXAGON_TOOLS_ROOT:?HEXAGON_TOOLS_ROOT must point at the Hexagon Tools for NPU builds}"
  test -d "$HEXAGON_SDK_ROOT" && test -d "$HEXAGON_TOOLS_ROOT"
fi
FLAGS=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.10
  -DCMAKE_PROJECT_hearth_transcribe_cpp_INCLUDE="$REPO/scripts/speech/expansion/adapter.cmake"
  -DTRANSCRIBE_SOURCE="$USED_SOURCE" -DHEARTH_CPP="$REPO/common-jni/src/main/cpp" -DHEARTH_SPEECH_ACCELERATION="$COMPUTE")
if [ "$PLATFORM" = android ]; then
  NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/27.0.12077973}"
  FLAGS+=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a
    -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON)
fi
if [ "$COMPUTE" = npu ]; then
  FLAGS+=(-DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT"
    -DHEARTH_GGML_DIR="$HEXAGON_OUT/lib" -DHEARTH_GGML_INCLUDE_DIR="$LLAMA_SRC/ggml/include")
fi
if [ "$COMPUTE" = vulkan ]; then
  DEPS="$REPO/build/translation-runtime"
  test "$(git -C "$DEPS/Vulkan-Headers" rev-parse HEAD)" = 19725e4d48082fe78e26622b15d3080ccd54112b
  test "$(git -C "$DEPS/SPIRV-Headers" rev-parse HEAD)" = 01e0577914a75a2569c846778c2f93aa8e6feddd
  GLSLC="${HEARTH_GLSLC:-$DEPS/shaderc-bottle/shaderc/2026.4/bin/glslc}"
  test -x "$GLSLC"
  FLAGS+=(-DVulkan_INCLUDE_DIR="$DEPS/Vulkan-Headers/include" -DVulkan_GLSLC_EXECUTABLE="$GLSLC"
    -DHEARTH_SPIRV_HEADERS="$DEPS/SPIRV-Headers/include"
    -DSPIRV-Headers_DIR="$DEPS/vulkan-deps/share/cmake/SPIRV-Headers")
  git -C "$SOURCE" apply "$REPO/scripts/speech/patches/ggml-vulkan-vk11-spike-shaders.patch"
  SHADERS_PATCHED=1
fi
cmake -S "$WORK/project" -B "$OUTPUT/cmake" "${FLAGS[@]}"
TARGET=hearth_transcribe_cpp
if [ "$COMPUTE" != cpu ]; then TARGET="${TARGET}_$COMPUTE"; fi
cmake --build "$OUTPUT/cmake" --target "$TARGET" -j "${HEARTH_BUILD_JOBS:-4}"
restore_shaders
if [ "$PLATFORM" = android ]; then
  case "$(uname -s)" in Darwin) HOST=darwin-x86_64;; Linux) HOST=linux-x86_64;; *) exit 2;; esac
  LIB="$(find "$OUTPUT/cmake" -name "lib$TARGET.so" -type f | head -1)"
  test -n "$LIB"
  "$NDK/toolchains/llvm/prebuilt/$HOST/bin/llvm-strip" --strip-unneeded "$LIB"
else LIB="$(find "$OUTPUT/cmake" -name "lib$TARGET.dylib" -o -name "lib$TARGET.so" | head -1)"; fi
cp "$LIB" "$OUTPUT/lib/"
if [ "$COMPUTE" = npu ]; then
  # The DSP skeletons are the staged copies from the unified ggml build.
  for arch in "${HTP_ARCHS[@]}"; do
    SKEL="$HEXAGON_OUT/lib/libggml-htp-$arch.so"
    test -f "$SKEL"
    cp "$SKEL" "$OUTPUT/lib/"
  done
  git -C "$LLAMA_SRC" rev-parse HEAD > "$OUTPUT/ggml-revision.txt"
else
  sed -n 's/^sha:[[:space:]]*\([0-9a-f]\{40\}\)$/\1/p' "$USED_SOURCE/ggml/UPSTREAM" | head -1 > "$OUTPUT/ggml-revision.txt"
fi
test -s "$OUTPUT/ggml-revision.txt"
python3 "$REPO/scripts/speech/expansion-runtime-sources.py" > "$OUTPUT/build-sources.final.json"
cmp "$OUTPUT/build-sources.pending.json" "$OUTPUT/build-sources.final.json"
mv "$OUTPUT/build-sources.final.json" "$OUTPUT/build-sources.json"
rm "$OUTPUT/build-sources.pending.json"
printf 'Built %s\n' "$OUTPUT/lib/$(basename "$LIB")"
