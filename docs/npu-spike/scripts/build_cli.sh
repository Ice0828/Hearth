#!/usr/bin/env bash
# Cross-compile npu_whisper_cli for arm64 Android (NDK 27, API 29+).
# Usage: build_cli.sh <onnxruntime-headers-dir> <output-binary>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HEADERS="${1:?need onnxruntime headers dir (extracted from onnxruntime-android-qnn AAR)}"
OUT="${2:-build/npu_whisper_cli}"
NDK="${ANDROID_NDK_HOME:-/home/cww/Android/Sdk/ndk/27.0.12077973}"
CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang++"

mkdir -p "$(dirname "$OUT")"
"$CXX" -O3 -std=c++17 -march=armv8.2-a+fp16 -I"$HEADERS" \
    "$HERE/npu_whisper_cli.cpp" -o "$OUT" -ldl -llog -pthread
ls -l "$OUT"
file "$OUT"
