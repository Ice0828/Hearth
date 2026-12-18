#!/usr/bin/env bash
# Build + run the matmul-tile lab under the RTX protocol (RTX 4060 only; never
# the Intel iGPU). Usage: ./run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BIN="$HERE/matmul_lab"
VKINC=""
for d in "${VK_HEADERS_DIR:-}" "$ROOT/build/translation-runtime/Vulkan-Headers/include" /usr/include /usr/local/include; do
  if [ -n "$d" ] && [ -f "$d/vulkan/vulkan.h" ]; then VKINC="$d"; break; fi
done
if [ -z "$VKINC" ]; then echo "Set VK_HEADERS_DIR to Vulkan-Headers/include" >&2; exit 2; fi
glslc --target-env=vulkan1.1 "$HERE/matmul_naive.comp" -o "$HERE/matmul_naive.spv"
glslc --target-env=vulkan1.1 "$HERE/matmul_tiled.comp" -o "$HERE/matmul_tiled.spv"
g++ -O2 -std=c++17 -I"$VKINC" "$HERE/main.cpp" -L/usr/lib -lvulkan -o "$BIN"

TIMEOUT="${HEARTH_RTX_TIMEOUT:-120}"
timeout $((TIMEOUT + 120)) flock -w 900 /tmp/hearth-rtx.lock bash -c '
  set -euo pipefail
  systemctl --user stop qwen4-strata
  trap "systemctl --user start qwen4-strata" EXIT
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  timeout "$1" "$2" "$3" "$4"
' _ "$TIMEOUT" "$BIN" "$HERE/matmul_naive.spv" "$HERE/matmul_tiled.spv"
if [ "$(systemctl --user is-active qwen4-strata 2>/dev/null || true)" != "active" ]; then
  systemctl --user start qwen4-strata || true
  echo "WARNING: qwen4-strata restarted after run" >&2
fi
