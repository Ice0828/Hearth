#!/usr/bin/env bash
# Rebuild the optional ARM64 Hexagon Whisper runtime from the pinned llama.cpp
# PR #34082 source tree and the plugin in common-jni/src/main/cpp/whisper/hexagon.
#
# Inputs (override with env):
#   HEARTH_HEXAGON_ROOT       working root (default: build/whisper-hexagon-toolchain under repo)
#   LLAMA_SRC                 llama.cpp checkout at fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee
#   HEXAGON_ROOTFS            unpacked Snapdragon Toolchain rootfs (Debian trixie + Hexagon SDK 6.7.0.0)
#   ANDROID_NDK_HOME          Android NDK 27.0.12077973
#   HEARTH_HEXAGON_BUILD      CMake build directory
#   HEARTH_HTP_ARCHS          space-separated HTP skel versions (default: v69 v73 v75 v79 v81 v85;
#                             every arch the pinned ggml-hexagon CMakeLists builds and the SDK 6.7 rootfs
#                             has qurt/toolchain libs for)
#
# The rootfs is the amd64 image ghcr.io/snapdragon-toolchain/arm64-android:v0.8
# (manifest digest pinned in scripts/whisper/hexagon/README.md). bwrap binds it
# as / so the host needs no Docker/root. If bwrap or the rootfs is absent but
# /opt/hexagon/6.7.0.0 is installed on the host, the script configures directly.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
ROOT="${HEARTH_HEXAGON_ROOT:-$REPO/build/whisper-hexagon-toolchain}"
LLAMA_SRC="${LLAMA_SRC:-$ROOT/src/llama.cpp}"
ROOTFS="${HEXAGON_ROOTFS:-$ROOT/rootfs}"
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-/home/cww/Android/Sdk/ndk/27.0.12077973}}"
BUILD="${HEARTH_HEXAGON_BUILD:-$ROOT/build}"
OUT="${HEARTH_HEXAGON_OUT:-$ROOT/out}"
LLAMA_PIN="fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee"
PLUGIN_SRC="$REPO/common-jni/src/main/cpp/whisper/hexagon"
PATCH_FILE="$REPO/scripts/whisper/hexagon/patches/0001-hexagon-fa-m1-hvx.patch"
RELEASE_SESSION_PATCH="$REPO/scripts/whisper/hexagon/patches/0002-hexagon-release-session.patch"
PREFIX_MAP_PATCH="$REPO/scripts/speech/patches/ggml-hexagon-htp-prefix-map.patch"
COMPAT_PATCH="$REPO/scripts/speech/patches/ggml-1.2.0-transcribe-compat.patch"

[[ -d "$LLAMA_SRC/.git" ]] || {
  echo "Missing pinned llama.cpp checkout: $LLAMA_SRC" >&2
  echo "  git clone https://github.com/ggml-org/llama.cpp '$LLAMA_SRC'" >&2
  echo "  git -C '$LLAMA_SRC' checkout --detach $LLAMA_PIN" >&2
  exit 2
}
actual="$(git -C "$LLAMA_SRC" rev-parse HEAD)"
if [[ "$actual" != "$LLAMA_PIN" ]]; then
  echo "llama.cpp revision $actual != pinned $LLAMA_PIN" >&2
  exit 2
fi
if ! grep -q 'opt_fa_m1_hvx' "$LLAMA_SRC/ggml/src/ggml-hexagon/ggml-hexagon.cpp"; then
  git -C "$LLAMA_SRC" apply "$PATCH_FILE"
fi
# Every htp-v* skel is an ExternalProject sub-build with its own cache, so the
# parent -ffile-prefix-map never reaches it and the DSP ELF would embed this
# checkout's absolute path in .rodata. The map targets are relative, which keeps
# each skel byte-identical to the one the expansion NPU recipe produces.
if ! grep -q 'ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=ggml/src/ggml-hexagon' \
    "$LLAMA_SRC/ggml/src/ggml-hexagon/CMakeLists.txt"; then
  git -C "$LLAMA_SRC" apply "$PREFIX_MAP_PATCH"
fi
# The shared ggml also serves Cohere NPU, so carry transcribe.cpp's ggml
# compatibility patch (registration filter + device_uuid) on the same tree.
# The patch is rooted at ggml/; apply it with --directory=ggml from the repo.
if ! grep -q 'ggml_backend_set_reg_filter' "$LLAMA_SRC/ggml/include/ggml-backend.h"; then
  git -C "$LLAMA_SRC" apply --check --directory=ggml "$COMPAT_PATCH"
  git -C "$LLAMA_SRC" apply --directory=ggml "$COMPAT_PATCH"
fi
# Release the HTP session/VTCM once both plugins free their last HTP backend.
if ! grep -q 'ggml_backend_hexagon_release_session' "$LLAMA_SRC/ggml/include/ggml-hexagon.h"; then
  git -C "$LLAMA_SRC" apply --check "$RELEASE_SESSION_PATCH"
  git -C "$LLAMA_SRC" apply "$RELEASE_SESSION_PATCH"
fi
mkdir -p "$LLAMA_SRC/examples/hearth-whisper-hexagon"
cp -a "$PLUGIN_SRC/whisper_hexagon_plugin.cpp" "$PLUGIN_SRC/CMakeLists.txt" "$PLUGIN_SRC/exports.map" \
  "$LLAMA_SRC/examples/hearth-whisper-hexagon/"
if ! grep -q 'examples/hearth-whisper-hexagon/CMakeLists.txt' "$LLAMA_SRC/CMakeLists.txt"; then
  python3 - "$LLAMA_SRC/CMakeLists.txt" <<'PY'
import sys
p = sys.argv[1]
text = open(p).read()
guard = '''
# Hearth Whisper Hexagon plugin
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/hearth-whisper-hexagon/CMakeLists.txt")
    add_subdirectory(examples/hearth-whisper-hexagon)
endif()
'''
if 'examples/hearth-whisper-hexagon/CMakeLists.txt' not in text:
    open(p, 'a').write(guard)
PY
fi

HTP_ARCHS="${HEARTH_HTP_ARCHS:-v69 v73 v75 v79 v81 v85}"
for arch in $HTP_ARCHS; do
  case "$arch" in
    v69|v73|v75|v79|v81|v85) ;;
    *) echo "Unsupported HTP arch: $arch (expected v69 v73 v75 v79 v81 v85)" >&2; exit 2;;
  esac
done

HX="${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}"
HT="${HEXAGON_TOOLS_ROOT:-$HX/tools/HEXAGON_Tools/21.0.04}"
CFLAGS="-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -flto -D_GNU_SOURCE"
# These are shipped binaries: map the source root so __FILE__ in ggml's
# assertions does not leak the builder's home directory into .rodata. The map
# target is relative, so the bytes do not depend on where the checkout lives.
CFLAGS="$CFLAGS -ffile-prefix-map=$LLAMA_SRC=llama.cpp"
# The HTP interface stub is generated into the build tree by the Hexagon SDK's
# build_idl(), so __FILE__ would otherwise carry the absolute build directory.
CFLAGS="$CFLAGS -ffile-prefix-map=$BUILD/ggml/src/ggml-hexagon=ggml/src/ggml-hexagon"
mkdir -p "$BUILD" "$OUT/lib"
run_build() {
  local FLAGS="$1"
  cmake -S "$LLAMA_SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
    -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
    -DCMAKE_C_FLAGS_RELEASE='-O3 -DNDEBUG' -DCMAKE_CXX_FLAGS_RELEASE='-O3 -DNDEBUG' \
    -DHEXAGON_SDK_ROOT="$HX" -DHEXAGON_TOOLS_ROOT="$HT" -DPREBUILT_LIB_DIR=android_aarch64 \
    -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENCL=OFF -DGGML_HEXAGON=ON -DLLAMA_OPENSSL=OFF \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_COMMON=OFF \
    -DHEARTH_REPO_DIR="$REPO"
  local targets=()
  local arch
  for arch in $HTP_ARCHS; do targets+=("htp-$arch"); done
  cmake --build "$BUILD" --target "${targets[@]}" ggml-hexagon hearth_whisper_hexagon -j "${HEARTH_BUILD_JOBS:-16}"
}
if [[ -d "$ROOTFS" ]] && command -v bwrap >/dev/null 2>&1; then
  bwrap --bind "$ROOTFS" / --dev-bind /dev /dev --proc /proc --bind /sys /sys \
    --bind /home /home --bind /tmp /tmp --bind "$REPO" "$REPO" --bind "$ROOT" "$ROOT" \
    --setenv ANDROID_NDK_ROOT "$NDK" --setenv HEXAGON_SDK_ROOT "$HX" --setenv HEXAGON_TOOLS_ROOT "$HT" \
    --chdir "$REPO" /bin/bash -c "$(declare -f run_build); LLAMA_SRC='$LLAMA_SRC' BUILD='$BUILD' NDK='$NDK' HX='$HX' HT='$HT' REPO='$REPO' HTP_ARCHS='$HTP_ARCHS' run_build '$CFLAGS'"
else
  [[ -d "$HX" ]] || { echo "Missing Hexagon SDK at $HX and rootfs $ROOTFS" >&2; exit 2; }
  run_build "$CFLAGS"
fi
cp "$BUILD/bin/libhearth_whisper_hexagon.so" "$BUILD"/bin/libggml.so "$BUILD"/bin/libggml-base.so \
  "$BUILD"/bin/libggml-cpu.so "$BUILD"/bin/libggml-hexagon.so "$OUT/lib/"
for arch in $HTP_ARCHS; do
  cp "$BUILD/ggml/src/ggml-hexagon/libggml-htp-$arch.so" "$OUT/lib/"
done
echo "HEARTH_HEXAGON_BUILD=$BUILD"
echo "HEARTH_HEXAGON_OUT=$OUT"
