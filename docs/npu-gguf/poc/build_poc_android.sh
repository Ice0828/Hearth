#!/bin/bash
# Cross-compile the Hearth Whisper NPU POC runner (`whisper-poc`) plus the
# Hexagon v69 backend inside the unpacked Snapdragon Toolchain rootfs via bwrap.
# Prereqs: extract_toolchain.sh, docs/npu-gguf/poc/install_poc.sh, PR #34082 tree.
# Env overrides: ROOT (default /home/cww/Downloads/npu-gguf), NDK, SRC, BUILD.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-/home/cww/Downloads/npu-gguf}"
SRC="${SRC:-$ROOT/src/llama.cpp}"
BUILD="${BUILD:-$ROOT/build-android-poc}"
NDK="${NDK:-/home/cww/Android/Sdk/ndk/27.0.12077973}"
ROOTFS="$ROOT/rootfs"
HX=/opt/hexagon/6.7.0.0
HT=$HX/tools/HEXAGON_Tools/21.0.04
OUT="${OUT:-$ROOT/pkg-poc-android}"
"$HERE/install_poc.sh" "$SRC"
# Optional backend tuning patch (M=1 FA -> HVX; see patches/0001-hexagon-fa-m1-hvx.patch)
if [ -f "$HERE/patches/0001-hexagon-fa-m1-hvx.patch" ] && ! grep -q "opt_fa_m1_hvx" "$SRC/ggml/src/ggml-hexagon/ggml-hexagon.cpp"; then
    git -C "$SRC" apply "$HERE/patches/0001-hexagon-fa-m1-hvx.patch"
fi
mkdir -p "$BUILD" "$OUT/lib"
CFLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto -D_GNU_SOURCE"
TARGETS="htp-v69 ggml-hexagon whisper-poc"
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
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_COMMON=OFF
cmake --build '$BUILD' --target $TARGETS -j 16
"
cp "$BUILD/bin/whisper-poc" "$OUT/whisper-poc"
cp "$BUILD"/bin/libggml*.so "$OUT/lib/"
cp "$BUILD/ggml/src/ggml-hexagon/libggml-htp-v69.so" "$OUT/lib/"
echo "OUT=$OUT"
ls -la "$OUT" "$OUT/lib"
