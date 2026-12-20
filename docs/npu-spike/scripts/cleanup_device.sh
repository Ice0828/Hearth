#!/usr/bin/env bash
# Remove the spike payload from the phone (/data/local/tmp/hearth-r5-npu).
set -euo pipefail
SERIAL="${ANDROID_SERIAL:-b01b1c26}"
flock /tmp/hearth-phone.lock bash -c "timeout 30 adb -s $SERIAL shell 'rm -rf /data/local/tmp/hearth-r5-npu && ls -d /data/local/tmp/hearth-r5-npu 2>&1 || true'"
