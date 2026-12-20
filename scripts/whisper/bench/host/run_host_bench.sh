#!/usr/bin/env bash
# L1 host microbenchmark wrapper. Owns the RTX protocol:
#   * flock /tmp/hearth-rtx.lock
#   * systemctl --user stop qwen4-strata with trap restart on EXIT
#   * VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json (never Intel iGPU)
#   * timeout around the GPU workload
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TIMEOUT="${HEARTH_RTX_TIMEOUT:-600}"
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  echo "Usage: scripts/whisper/bench/host/run_host_bench.sh [host_bench.py options]"
  echo "Example: run_host_bench.sh --before-dir /tmp/r5-base-lib --after-dir build/whisper-runtime/host"
  exit 0
fi

set +e
timeout $((TIMEOUT + 120)) flock -w 900 /tmp/hearth-rtx.lock bash -c '
  set -euo pipefail
  systemctl --user stop qwen4-strata
  trap "systemctl --user start qwen4-strata" EXIT
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  export HEARTH_HOST_BENCH_WRAPPED=1
  timeout "$1" python3 "$2" "${@:3}"
' _ "$TIMEOUT" "$HERE/host_bench.py" "$@"
rc=$?
set -e
if [ "$(systemctl --user is-active qwen4-strata 2>/dev/null || true)" != "active" ]; then
  echo "[host-bench] WARNING: qwen4-strata not active after run; restarting" >&2
  systemctl --user start qwen4-strata || true
fi
exit $rc
