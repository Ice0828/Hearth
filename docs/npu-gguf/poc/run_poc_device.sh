#!/system/bin/sh
# Device-side launcher for the Hearth Whisper NPU POC.
# Usage: sh run_poc_device.sh ./whisper-poc -m models/... -f ...
DIR=/data/local/tmp/hearth-r5-npu-poc
export LD_LIBRARY_PATH=$DIR/lib
export GGML_HEXAGON_LIBHTP_DIR=$DIR/lib
cd $DIR || exit 1
exec "$@"
