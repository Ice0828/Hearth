#!/usr/bin/env bash
# Full device run + host validation for the OpenCL spike (Adreno 730 only).
# Every adb invocation is serialized on /tmp/hearth-phone.lock with its own timeout.
# Results: results/raw/*.log, results/validate-*.log, results/summary.json
# Dumps (multi-MB binaries) and binaries live outside the repo under $OUT_DIR.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SERIAL="${SERIAL:-b01b1c26}"
BIN_DIR="${BIN_DIR:-/home/cww/Downloads/opencl-spike/bin}"
DUMP_DIR="${DUMP_DIR:-/home/cww/Downloads/opencl-spike/build/dumps}"
RAW_DIR="$HERE/results/raw"
RES_DIR="$HERE/results"
DEVDIR="/data/local/tmp/hearth-r5-opencl"

mkdir -p "$RAW_DIR" "$DUMP_DIR" "$RES_DIR"

adb_locked() {
  local t="$1"; shift
  flock /tmp/hearth-phone.lock bash -c "timeout $t adb -s $SERIAL $*"
}

run_dev() {
  local t="$1"; local cmd="$2"
  flock /tmp/hearth-phone.lock bash -c "timeout $t adb -s $SERIAL shell 'cd $DEVDIR && $cmd'"
}

push_files() {
  flock /tmp/hearth-phone.lock bash -c "
    timeout 30 adb -s $SERIAL shell 'mkdir -p $DEVDIR/out'
    timeout 60 adb -s $SERIAL push '$BIN_DIR/cl_probe' '$DEVDIR/cl_probe'
    timeout 60 adb -s $SERIAL push '$BIN_DIR/cl_bench' '$DEVDIR/cl_bench'
    timeout 30 adb -s $SERIAL shell 'chmod +x $DEVDIR/cl_probe $DEVDIR/cl_bench'
  "
}

pull_dump() {
  local remote="$1" localname="$2"
  flock /tmp/hearth-phone.lock bash -c "timeout 120 adb -s $SERIAL pull '$DEVDIR/out/$remote' '$DUMP_DIR/$localname'"
}

echo "== push =="
push_files

echo "== probe x3 =="
for i in 1 2 3; do
  flock /tmp/hearth-phone.lock bash -c "timeout 90 adb -s $SERIAL shell 'cd $DEVDIR && timeout 60 ./cl_probe'" \
    > "$RAW_DIR/probe-$i.log" 2>&1
done
cp "$RAW_DIR/probe-1.log" "$RES_DIR/opencl_caps.txt"

echo "== SAXPY/probe repeats summary =="
grep -h "saxpy repeats" "$RAW_DIR"/probe-*.log

echo "== GEMM tuning variants (shape A, 3 runs each) =="
for v in v1 v5 v8 v11 v14; do
  for i in 1 2 3; do
    run_dev 90 "timeout 60 ./cl_bench gemm $v 1024 1500 1024 3" > "$RAW_DIR/gemm-$v-A-$i.log" 2>&1
  done
done

echo "== GEMM v15 shapes x3 =="
for shape in "A 1024 1500 1024" "B 1024 1500 4096" "C 4096 1500 1024"; do
  set -- $shape
  tag=$1; m=$2; n=$3; k=$4
  for i in 1 2 3; do
    run_dev 90 "timeout 60 ./cl_bench gemm v15 $m $n $k 5" > "$RAW_DIR/gemm-v15-$tag-$i.log" 2>&1
  done
  run_dev 120 "timeout 90 ./cl_bench gemm v15 $m $n $k 1 out/gemm-v15-$tag.bin" > "$RAW_DIR/gemm-v15-$tag-dump.log" 2>&1
  pull_dump "gemm-v15-$tag.bin" "gemm-v15-$tag.bin"
  timeout 180 "$BIN_DIR/host_validate" gemm "$m" "$n" "$k" "$DUMP_DIR/gemm-v15-$tag.bin" \
    > "$RES_DIR/validate-gemm-v15-$tag.log" 2>&1
  cat "$RES_DIR/validate-gemm-v15-$tag.log"
done

echo "== FA v1 shapes x3 =="
for shape in "self1500 1500 1500" "cross448 448 1500" "self448 448 448"; do
  set -- $shape
  tag=$1; nq=$2; nkv=$3
  for i in 1 2 3; do
    run_dev 180 "timeout 150 ./cl_bench fa v1 $nq $nkv 16 5" > "$RAW_DIR/fa-$tag-$i.log" 2>&1
  done
  run_dev 120 "timeout 90 ./cl_bench fa v1 $nq $nkv 16 1 out/fa-$tag.bin" > "$RAW_DIR/fa-$tag-dump.log" 2>&1
  pull_dump "fa-$tag.bin" "fa-$tag.bin"
  timeout 180 "$BIN_DIR/host_validate" fa "$nq" "$nkv" 16 "$DUMP_DIR/fa-$tag.bin" \
    > "$RES_DIR/validate-fa-$tag.log" 2>&1
  cat "$RES_DIR/validate-fa-$tag.log"
done

echo "== aggregate =="
python3 "$HERE/scripts/aggregate.py" "$RAW_DIR" "$RES_DIR/summary.json"

echo "== cleanup device =="
if [ "${KEEP_DEVICE:-0}" != "1" ]; then
  flock /tmp/hearth-phone.lock bash -c "timeout 30 adb -s $SERIAL shell 'rm -rf $DEVDIR'"
fi
echo "done"
