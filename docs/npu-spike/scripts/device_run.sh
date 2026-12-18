#!/usr/bin/env bash
# Push payload, run the NPU Whisper CLI on the phone, pull logs back, clean up.
# Usage: device_run.sh [workdir] [fixture ...]
# All adb calls are serialized with flock /tmp/hearth-phone.lock and timeout'd.
set -euo pipefail

WORK="${1:-/tmp/hearth-npu}"; shift || true
FIXTURES=("$@"); [ ${#FIXTURES[@]} -eq 0 ] && FIXTURES=(sample_16k negation_trim negation jfk_trim)
SERIAL="${ANDROID_SERIAL:-b01b1c26}"
REMOTE=/data/local/tmp/hearth-r5-npu
RUNS="${RUNS:-3}"
OUT="$WORK/results"
mkdir -p "$OUT"

flock /tmp/hearth-phone.lock bash -c "
set -e
timeout 20 adb -s $SERIAL shell 'mkdir -p $REMOTE/lib $REMOTE/model $REMOTE/assets $REMOTE/audio'
timeout 180 adb -s $SERIAL push '$WORK/device/npu_whisper_cli' '$REMOTE/' >/dev/null
timeout 180 adb -s $SERIAL push '$WORK/device/lib/.' '$REMOTE/lib/' >/dev/null
timeout 120 adb -s $SERIAL push '$WORK/device/assets/.' '$REMOTE/assets/' >/dev/null
timeout 120 adb -s $SERIAL push '$WORK/device/model/.' '$REMOTE/model/' >/dev/null
timeout 120 adb -s $SERIAL push '$WORK/device/audio/.' '$REMOTE/audio/' >/dev/null
timeout 20 adb -s $SERIAL shell 'chmod 755 $REMOTE/npu_whisper_cli; chmod 644 $REMOTE/lib/*'
for w in ${FIXTURES[*]}; do
  echo \"====FIXTURE \$w\"
  timeout 150 adb -s $SERIAL shell \"cd $REMOTE && export ADSP_LIBRARY_PATH=$REMOTE/lib && $REMOTE/npu_whisper_cli --lib-dir $REMOTE/lib --enc $REMOTE/model/encoder.onnx --dec $REMOTE/model/decoder.onnx --filters $REMOTE/assets/mel_filters.bin --vocab $REMOTE/assets/whisper_vocab.json --wav $REMOTE/audio/\$w.wav --runs $RUNS 2>&1\"
done
" > "$OUT/device_run.out" 2> "$OUT/device_run.err"
cat "$OUT/device_run.out"
