#!/usr/bin/env bash
# Read-only device inventory for HTP/SNPE/QNN (serialized with flock + timeout).
set -uo pipefail
SERIAL="${ANDROID_SERIAL:-b01b1c26}"
OUT="${1:-/tmp/hearth-npu/inventory}"
mkdir -p "$OUT"
run() { flock /tmp/hearth-phone.lock bash -c "timeout 30 adb -s $SERIAL shell '$1'" > "$OUT/$2" 2>&1 || true; }
run 'getprop ro.soc.model; getprop ro.board.platform; getprop ro.hardware; getprop ro.build.version.release; getprop ro.build.version.sdk' props.txt
run 'ls -l /vendor/lib64 | grep -i -E "snpe|qnn|htp|dsp"; echo ---; ls -l /vendor/lib/rfsa/adsp | grep -i -E "snpe|qnn|htp"' libs.txt
run 'cat /vendor/etc/public.libraries.txt; echo ---; ls /vendor/etc | grep -i -E "htp|dsp|snpe|qnn"' public_libs_and_etc.txt
run 'strings /vendor/lib64/libSNPE.so | grep -i -E "snpe|version|htp" | head -40' snpe_strings.txt
run 'getprop | grep -i -E "htp|dsp|soc|npu|snpe"' props_htp.txt
echo "wrote $OUT"
