#!/usr/bin/env bash
# Cross-compile cl_probe/cl_bench for Android (NDK r27) and host_validate for the host.
# Requires OpenCL headers (Khronos OpenCL-Headers) at $OPENCL_HEADERS:
#   mkdir -p ~/Downloads/opencl-spike && cd ~/Downloads/opencl-spike
#   curl -sL https://github.com/KhronosGroup/OpenCL-Headers/archive/refs/heads/main.tar.gz \
#     | tar xz && mv OpenCL-Headers-main OpenCL-Headers
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
NDK="${ANDROID_NDK_HOME:-/home/cww/Android/Sdk/ndk/27.0.12077973}"
CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
OPENCL_HEADERS="${OPENCL_HEADERS:-/home/cww/Downloads/opencl-spike/OpenCL-Headers}"
OUT_DIR="${OUT_DIR:-/home/cww/Downloads/opencl-spike/bin}"
BUILD_DIR="${BUILD_DIR:-/home/cww/Downloads/opencl-spike/build}"

mkdir -p "$OUT_DIR" "$BUILD_DIR"
python3 "$HERE/scripts/embed_kernels.py" "$HERE/src/kernels" "$BUILD_DIR/kernels_embed.h"

"$CXX" -std=c++17 -O2 -fPIE -pie -static-libstdc++ \
  -I"$OPENCL_HEADERS" -DCL_TARGET_OPENCL_VERSION=300 -DCL_USE_DEPRECATED_OPENCL_1_2_APIS \
  "$HERE/src/cl_probe.cpp" -ldl -lm -o "$OUT_DIR/cl_probe"

"$CXX" -std=c++17 -O2 -fPIE -pie -static-libstdc++ \
  -I"$OPENCL_HEADERS" -I"$BUILD_DIR" \
  -DCL_TARGET_OPENCL_VERSION=300 -DCL_USE_DEPRECATED_OPENCL_1_2_APIS \
  "$HERE/src/cl_bench.cpp" -ldl -lm -o "$OUT_DIR/cl_bench"

g++ -std=c++17 -O3 -march=native -fopenmp \
  "$HERE/src/host_validate.cpp" -o "$OUT_DIR/host_validate"

echo "built: $OUT_DIR/{cl_probe,cl_bench,host_validate}"
