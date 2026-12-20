#!/system/bin/sh
# Device-side launcher: sets lib paths for the ggml-hexagon package in /data/local/tmp/hearth-r5-npu-gguf/lib
DIR=/data/local/tmp/hearth-r5-npu-gguf/lib
export LD_LIBRARY_PATH=$DIR
export GGML_HEXAGON_LIBHTP_DIR=$DIR
cd $DIR || exit 1
exec "$@"
