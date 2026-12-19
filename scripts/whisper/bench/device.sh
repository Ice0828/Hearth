#!/usr/bin/env bash
# L2 device benchmark: push the Whisper Vulkan runtime + bench + model to the
# owner's phone (b01b1c26), run the four fixtures serially, verify transcripts
# against the golden text, and write a JSON report.
#
# Every adb call is internally wrapped with `flock -w ... /tmp/hearth-phone.lock`
# and a timeout; callers do NOT need to hold the phone lock themselves.
# Use --dry-run to print the planned commands without touching the device
# (exits 0).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
ORIG_ARGS=("$@")
BENCH_DIR="$REPO/scripts/whisper/bench"
SERIAL="${HEARTH_PHONE_SERIAL:-b01b1c26}"
REMOTE_DIR="${HEARTH_REMOTE_DIR:-/data/local/tmp/hearth-r5-bench}"
RUNTIME_DIR="${HEARTH_WHISPER_RUNTIME_DIR:-$REPO/build/whisper-runtime/android}"
BENCH_BIN="${HEARTH_WHISPER_BENCH_BIN:-}"
LIBCXX="${HEARTH_WHISPER_LIBCXX:-}"
MODEL="${HEARTH_WHISPER_MODEL:-/home/cww/Downloads/ggml-medium-q5_0.bin}"
MODEL_SHA="${HEARTH_WHISPER_MODEL_SHA:-19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f}"
FIXTURES_DIR="${HEARTH_WHISPER_FIXTURES:-}"
OUT_DIR="${HEARTH_WHISPER_OUT_DIR:-$REPO/build/whisper-bench-results}"
OUT=""
BASELINE=""
REPEATS=1
RUNS=1
PERF_LOGGER=0
DRY_RUN=0
CLEANUP=1
BENCH_TIMEOUT=300
FIXTURES=(sample_16k.wav negation_trim.wav negation.wav jfk_trim.wav)

usage() {
  cat <<'EOF'
Usage: scripts/whisper/bench/device.sh [options]

Options:
  --runtime-dir DIR     Directory containing libhearth_whisper_vulkan.so
                        (default: build/whisper-runtime/android)
  --bench-bin PATH      Android whisper_bench_android binary
  --libcxx PATH         libc++_shared.so (default: next to bench binary)
  --model PATH          Model file (default: /home/cww/Downloads/ggml-medium-q5_0.bin)
  --model-sha256 HEX    Expected model sha256
  --fixtures-dir DIR    Directory containing *.wav fixtures
  --fixtures LIST       Comma-separated subset (default: all four)
  --out-dir DIR         Output directory (default: build/whisper-bench-results)
  --out FILE            Output JSON path
  --repeats N           Batch repeats inside one bench process (default: 1)
  --runs N              Separate bench process runs per fixture (default: 1)
  --perf-logger         Run with GGML_VK_PERF_LOGGER=1 and parse per-op timings
  --baseline FILE       Compare result JSON against a baseline JSON (3% gate)
  --serial SERIAL       adb device serial (default: b01b1c26)
  --remote-dir DIR      Device scratch dir (default: /data/local/tmp/hearth-r5-bench)
  --bench-timeout SEC   Per-run timeout inside the device (default: 300)
  --keep-remote         Do not delete the device scratch dir on exit
  --dry-run             Print planned commands only; never touch adb (exit 0)
  -h, --help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --runtime-dir) RUNTIME_DIR="$2"; shift 2;;
    --bench-bin) BENCH_BIN="$2"; shift 2;;
    --libcxx) LIBCXX="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --model-sha256) MODEL_SHA="$2"; shift 2;;
    --fixtures-dir) FIXTURES_DIR="$2"; shift 2;;
    --fixtures)
      IFS=',' read -r -a FIXTURES <<< "$2"
      shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --repeats) REPEATS="$2"; shift 2;;
    --runs) RUNS="$2"; shift 2;;
    --perf-logger) PERF_LOGGER=1; shift;;
    --baseline) BASELINE="$2"; shift 2;;
    --serial) SERIAL="$2"; shift 2;;
    --remote-dir) REMOTE_DIR="$2"; shift 2;;
    --bench-timeout) BENCH_TIMEOUT="$2"; shift 2;;
    --keep-remote) CLEANUP=0; shift;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
  esac
done

if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$RUNS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--repeats and --runs must be positive integers" >&2
  exit 2
fi

# Resolve default artifacts.
if [ -z "$BENCH_BIN" ]; then
  for cand in \
    "$REPO/build/whisper-android-bench/stage/whisper_bench_android" \
    "$REPO/build/whisper-android-bench/whisper_bench_android" \
    "$REPO/../hearth-vulkan-2b/build/whisper-android-bench/stage/whisper_bench_android"; do
    if [ -f "$cand" ]; then BENCH_BIN="$cand"; break; fi
  done
  BENCH_BIN="${BENCH_BIN:-$REPO/build/whisper-android-bench/stage/whisper_bench_android}"
fi
if [ -z "$LIBCXX" ]; then
  if [ -f "$(dirname "$BENCH_BIN")/libc++_shared.so" ]; then
    LIBCXX="$(dirname "$BENCH_BIN")/libc++_shared.so"
  elif [ -f "$REPO/../hearth-vulkan-2b/build/whisper-android-bench/stage/libc++_shared.so" ]; then
    LIBCXX="$REPO/../hearth-vulkan-2b/build/whisper-android-bench/stage/libc++_shared.so"
  else
    LIBCXX="$REPO/build/whisper-android-bench/stage/libc++_shared.so"
  fi
fi
if [ -z "$FIXTURES_DIR" ]; then
  for cand in \
    "$REPO/build/whisper-host-bench/fixtures" \
    "$REPO/../hearth-vulkan-2b/build/whisper-host-bench/fixtures"; do
    if [ -d "$cand" ]; then FIXTURES_DIR="$cand"; break; fi
  done
  FIXTURES_DIR="${FIXTURES_DIR:-$REPO/build/whisper-host-bench/fixtures}"
fi
DSO="$RUNTIME_DIR/libhearth_whisper_vulkan.so"
if [ -z "$OUT" ]; then
  tag="plain"; [ "$PERF_LOGGER" = 1 ] && tag="perflogger"
  OUT="$OUT_DIR/device-${tag}-$(date +%Y%m%d-%H%M%S).json"
fi

q() { printf '%q ' "$@"; }

# Print the command line that will actually be used to talk to the device.
adb_cmd() {
  local t="$1"; shift
  printf 'timeout %q flock -w 900 /tmp/hearth-phone.lock timeout %q adb -s %q' "$((t + 600))" "$t" "$SERIAL"
  for a in "$@"; do printf ' %q' "$a"; done
  printf '\n'
}

print_dry_run() {
  local perf_env=""
  [ "$PERF_LOGGER" = 1 ] && perf_env="GGML_VK_PERF_LOGGER=1 "
  echo "# dry-run: no adb commands are executed"
  adb_cmd 20 get-state
  adb_cmd 60 shell "mkdir -p '$REMOTE_DIR'"
  adb_cmd 180 push "$DSO" "$BENCH_BIN" "$LIBCXX" "$REMOTE_DIR/"
  adb_cmd 600 push "$MODEL" "$REMOTE_DIR/medium.bin"
  adb_cmd 180 push "$FIXTURES_DIR/." "$REMOTE_DIR/"
  adb_cmd 60 shell "chmod +x '$REMOTE_DIR/whisper_bench_android'"
  for f in "${FIXTURES[@]}"; do
    for ((r=1; r<=RUNS; r++)); do
      adb_cmd $((BENCH_TIMEOUT+60)) shell \
        "cd '$REMOTE_DIR' && ${perf_env}LD_LIBRARY_PATH='$REMOTE_DIR' timeout $BENCH_TIMEOUT ./whisper_bench_android medium.bin $MODEL_SHA $f vulkan $REPEATS 2>&1"
    done
  done
  echo "# report command:"
  printf 'python3 %q --runs-dir <raw> --out %q --fixtures-dir %q --fixtures %q --repeats %d --runs %d' \
    "$BENCH_DIR/device_report.py" "$OUT" "$FIXTURES_DIR" "${FIXTURES[*]}" "$REPEATS" "$RUNS"
  [ "$PERF_LOGGER" = 1 ] && printf ' --perf-logger'
  printf ' --model %q --model-sha256 %q\n' "$MODEL" "$MODEL_SHA"
  if [ -n "$BASELINE" ]; then
    printf 'python3 %q %q %q --diff-out <diff.json>\n' "$BENCH_DIR/compare.py" "$BASELINE" "$OUT"
  fi
  if [ "$CLEANUP" = 1 ]; then
    adb_cmd 60 shell "rm -rf '$REMOTE_DIR'"
  else
    echo "# --keep-remote: device scratch dir would be kept"
  fi
}

if [ "$DRY_RUN" = 1 ]; then
  print_dry_run
  exit 0
fi

# Local prerequisite validation.
for f in "$DSO" "$BENCH_BIN" "$LIBCXX" "$MODEL"; do
  [ -f "$f" ] || { echo "Missing local file: $f" >&2; exit 2; }
done
[ -d "$FIXTURES_DIR" ] || { echo "Missing fixtures directory: $FIXTURES_DIR" >&2; exit 2; }
for f in "${FIXTURES[@]}"; do
  [ -f "$FIXTURES_DIR/$f" ] || { echo "Missing fixture: $FIXTURES_DIR/$f" >&2; exit 2; }
done

# Ensure remote filename is always whisper_bench_android.
SHORT_BENCH="$(basename "$BENCH_BIN")"
BENCH_RENAME=0
[ "$SHORT_BENCH" != "whisper_bench_android" ] && BENCH_RENAME=1

# All adb access goes through this helper: flock with wait + per-command timeout.
phone_adb() {
  local t="$1"; shift
  # Outer timeout only bounds waiting for the shared phone lock; the inner
  # timeout bounds the adb command itself.
  timeout $((t + 600)) flock -w 900 /tmp/hearth-phone.lock timeout "$t" adb -s "$SERIAL" "$@"
}

PUSHED=0
cleanup() {
  if [ "$CLEANUP" = 1 ] && [ "$PUSHED" = 1 ]; then
    phone_adb 60 shell "rm -rf '$REMOTE_DIR'" >/dev/null 2>&1 || true
    PUSHED=0
  fi
}
trap cleanup EXIT

state_out="$(phone_adb 20 get-state 2>&1)" || {
  echo "ERROR: phone $SERIAL unavailable (adb get-state failed): $state_out" >&2
  exit 2
}
if [ "$(printf '%s' "$state_out" | tr -d '\r\n')" != "device" ]; then
  echo "ERROR: phone $SERIAL not in device state: $state_out" >&2
  exit 2
fi
serial_actual="$(phone_adb 20 shell getprop ro.serialno 2>/dev/null | tr -d '\r\n' || true)"

STAMP="$(date +%Y%m%d-%H%M%S)"
RAW_DIR="$OUT_DIR/raw-${STAMP}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/hearth-r5-bench.XXXXXX")"
mkdir -p "$RAW_DIR" "$(dirname "$OUT")"
trap 'rm -rf "$TMP_DIR"; cleanup' EXIT

echo "[device] serial=$SERIAL runtime=$DSO bench=$BENCH_BIN fixtures=$FIXTURES_DIR"
echo "[device] repeats=$REPEATS runs=$RUNS perfLogger=$PERF_LOGGER remote=$REMOTE_DIR"

phone_adb 60 shell "mkdir -p '$REMOTE_DIR'" >/dev/null
PUSHED=1
phone_adb 180 push "$DSO" "$LIBCXX" "$REMOTE_DIR/" >/dev/null
if [ "$BENCH_RENAME" = 1 ]; then
  phone_adb 180 push "$BENCH_BIN" "$REMOTE_DIR/whisper_bench_android" >/dev/null
else
  phone_adb 180 push "$BENCH_BIN" "$REMOTE_DIR/" >/dev/null
fi
phone_adb 600 push "$MODEL" "$REMOTE_DIR/medium.bin" >/dev/null
phone_adb 180 push "$FIXTURES_DIR/." "$REMOTE_DIR/" >/dev/null
phone_adb 60 shell "chmod +x '$REMOTE_DIR/whisper_bench_android'" >/dev/null

Dso_sha="$(sha256sum "$DSO" | awk '{print $1}')"
Bench_sha="$(sha256sum "$BENCH_BIN" | awk '{print $1}')"
Libcxx_sha="$(sha256sum "$LIBCXX" | awk '{print $1}')"
echo "[device] dso sha256=$Dso_sha"

perf_prefix=""
[ "$PERF_LOGGER" = 1 ] && perf_prefix="GGML_VK_PERF_LOGGER=1 "

for f in "${FIXTURES[@]}"; do
  for ((r=1; r<=RUNS; r++)); do
    log="$RAW_DIR/${f}.run${r}.log"
    cmd="cd '$REMOTE_DIR' && ${perf_prefix}LD_LIBRARY_PATH='$REMOTE_DIR' timeout $BENCH_TIMEOUT ./whisper_bench_android medium.bin $MODEL_SHA $f vulkan $REPEATS 2>&1"
    echo "[device] $f run $r/$RUNS -> $log"
    set +e
    phone_adb $((BENCH_TIMEOUT + 60)) shell "$cmd" > "$log" 2>&1
    rc=$?
    set -e
    if [ $rc -ne 0 ]; then
      echo "ERROR: device bench failed for $f run $r (rc=$rc)" >&2
      tail -20 "$log" >&2 || true
      exit 3
    fi
  done
done

extra="$TMP_DIR/extra.json"
cat > "$extra" <<EOF
{"serial": "$SERIAL", "roSerialno": "${serial_actual:-}", "dsoSha256": "$Dso_sha", "benchSha256": "$Bench_sha", "libcxxSha256": "$Libcxx_sha"}
EOF

perf_args=()
[ "$PERF_LOGGER" = 1 ] && perf_args+=(--perf-logger)

set +e
python3 "$BENCH_DIR/device_report.py" \
  --runs-dir "$RAW_DIR" --out "$OUT" --fixtures-dir "$FIXTURES_DIR" \
  --fixtures "${FIXTURES[@]}" --repeats "$REPEATS" --runs "$RUNS" \
  --kind device --device "$SERIAL" --runtime-dir "$RUNTIME_DIR" --bench-bin "$BENCH_BIN" \
  --model "$MODEL" --model-sha256 "$MODEL_SHA" \
  --commit "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)" \
  --command "scripts/whisper/bench/device.sh ${ORIG_ARGS[*]}" \
  --dso-sha256 "$Dso_sha" --bench-sha256 "$Bench_sha" --libcxx-sha256 "$Libcxx_sha" \
  --extra-json "$extra" "${perf_args[@]}"
report_rc=$?
set -e
if [ $report_rc -ne 0 ]; then
  echo "ERROR: device report validation failed (rc=$report_rc); JSON: $OUT" >&2
  exit $report_rc
fi

compare_rc=0
if [ -n "$BASELINE" ]; then
  set +e
  python3 "$BENCH_DIR/compare.py" "$BASELINE" "$OUT" --diff-out "$TMP_DIR/diff.json"
  compare_rc=$?
  set -e
  if [ -f "$TMP_DIR/diff.json" ]; then
    python3 - "$OUT" "$TMP_DIR/diff.json" <<'PY'
import json, sys
out, diff = sys.argv[1], sys.argv[2]
doc = json.load(open(out))
doc["baselineDiff"] = json.load(open(diff))
with open(out, "w") as f:
    json.dump(doc, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY
  fi
fi

echo "[device] result written: $OUT"
exit $compare_rc
