#!/bin/bash
# Build llama.cpp (PR #34082 branch log2/hexagon-v69-support, fe27d4c) for Android arm64
# with the Hexagon v69 backend, inside the unpacked Snapdragon Toolchain rootfs via bwrap.
# No docker, no root: bwrap binds the Debian trixie rootfs as / and runs native x86_64.
# Env overrides: ROOT (default /home/cww/Downloads/npu-gguf), NDK (default host SDK r27c), SRC, BUILD.
set -euo pipefail
ROOT="${ROOT:-/home/cww/Downloads/npu-gguf}"
SRC="${SRC:-$ROOT/src/llama.cpp}"
BUILD="${BUILD:-$ROOT/build-android}"
NDK="${NDK:-/home/cww/Android/Sdk/ndk/27.0.12077973}"
ROOTFS="$ROOT/rootfs"
HX=/opt/hexagon/6.7.0.0
HT=$HX/tools/HEXAGON_Tools/21.0.04
mkdir -p "$BUILD"
CFLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto -D_GNU_SOURCE"
TARGETS="${TARGETS:-htp-v69 ggml-hexagon llama-bench llama-completion test-backend-ops llama-quantize}"
bwrap --bind "$ROOTFS" / --dev-bind /dev /dev --proc /proc --bind /sys /sys --ro-bind /home /home \
  --bind "$ROOT" "$ROOT" \
  --setenv ANDROID_NDK_ROOT "$NDK" --setenv HEXAGON_SDK_ROOT "$HX" --setenv HEXAGON_TOOLS_ROOT "$HT" \
  --chdir "$ROOT" /bin/bash -c "
set -e
cmake -S '$SRC' -B '$BUILD' -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE='$NDK/build/cmake/android.toolchain.cmake' \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS='$CFLAGS' -DCMAKE_CXX_FLAGS='$CFLAGS' \
  -DCMAKE_C_FLAGS_RELEASE='-O3 -DNDEBUG' -DCMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG' \
  -DHEXAGON_SDK_ROOT='$HX' -DHEXAGON_TOOLS_ROOT='$HT' -DPREBUILT_LIB_DIR=android_aarch64 \
  -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENCL=OFF -DGGML_HEXAGON=ON -DLLAMA_OPENSSL=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_COMMON=ON
cmake --build '$BUILD' --target $TARGETS -j 16
cmake --install '$BUILD' --prefix '$ROOT/pkg-android'
"
echo BUILD_OK
