"""Shared Hexagon HTP DSP skeleton architecture list for staging and verification.

The pinned llama.cpp ggml-hexagon CMake builds these skeletons and the Hexagon
SDK 6.7.0.0 rootfs provides qurt/toolchain libraries for every one of them.
libggml-hexagon auto-detects the device arch and loads libggml-htp-v<arch>.so
from its own directory at runtime.
"""

HTP_ARCHS = ("v69", "v73", "v75", "v79", "v81", "v85")
HTP_SKELETON_FORMAT = "ELF32 little-endian DYN EM_QDSP6"


def dsp_skeleton_name(arch):
    return f"libggml-htp-{arch}.so"
