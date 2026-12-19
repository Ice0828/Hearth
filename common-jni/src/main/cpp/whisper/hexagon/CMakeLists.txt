# Hearth Whisper Hexagon runtime plugin. Built inside the llama.cpp PR #34082
# tree against the ggml shared target; HEARTH_REPO_DIR points at the Hearth
# worktree root so the plugin can reuse the vendored whisper.h ABI header.
set(TARGET hearth_whisper_hexagon)
if (NOT DEFINED HEARTH_REPO_DIR)
    message(FATAL_ERROR "HEARTH_REPO_DIR must point to the Hearth worktree root")
endif()
set(HEARTH_WHISPER_CPP_DIR "${HEARTH_REPO_DIR}/common-jni/src/main/cpp/whisper")

add_library(${TARGET} SHARED whisper_hexagon_plugin.cpp)
target_include_directories(${TARGET} PRIVATE
    "${HEARTH_WHISPER_CPP_DIR}"
    "${HEARTH_WHISPER_CPP_DIR}/upstream/include")
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
target_compile_options(${TARGET} PRIVATE -fvisibility=hidden -ffunction-sections -fdata-sections)
target_link_options(${TARGET} PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
    "-Wl,--exclude-libs,ALL"
    "-Wl,--gc-sections"
    "-Wl,-z,max-page-size=16384")
set_target_properties(${TARGET} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    OUTPUT_NAME "hearth_whisper_hexagon")
