#!/bin/bash
# Copy the Hearth Whisper NPU POC runner into a llama.cpp checkout (PR #34082)
# and add its CMake target to the top-level CMakeLists.txt.
set -euo pipefail
SRC="${1:-/home/cww/Downloads/npu-gguf/src/llama.cpp}"
HERE="$(cd "$(dirname "$0")" && pwd)"
DST="$SRC/examples/whisper-poc"
mkdir -p "$DST"
cp "$HERE/whisper_poc.cpp" "$DST/whisper_poc.cpp"
cp "$HERE/CMakeLists.txt" "$DST/CMakeLists.txt"
if ! grep -q "examples/whisper-poc" "$SRC/CMakeLists.txt"; then
    cat >> "$SRC/CMakeLists.txt" <<'EOF'

# Hearth r5 NPU POC (item 96): minimal Whisper GGUF runner
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/whisper-poc/CMakeLists.txt")
    add_subdirectory(examples/whisper-poc)
endif()
EOF
fi
echo "installed whisper-poc into $DST"
