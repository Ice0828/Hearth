# Expansion-only CMake project recipe for the explicit NPU runtime. The
# shared scripts/speech/transcribe-cpp.cmake is pinned by legacy speech and
# GPU runtime snapshots; keep NPU-specific build settings in this file.
cmake_minimum_required(VERSION 3.26)
project(hearth_transcribe_cpp LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(option BACKEND_DL CPU_ALL_VARIANTS NATIVE OPENMP METAL BLAS ACCELERATE CUDA VULKAN OPENCL CPU_KLEIDIAI)
  set(GGML_${option} OFF CACHE BOOL "" FORCE)
endforeach()
foreach(option BUILD_SHARED BUILD_TESTS BUILD_EXAMPLES BUILD_TOOLS ENABLE_VALIDATION_HOOKS USE_OPENMP USE_SYSTEM_BLAS METAL CUDA HIP GGML_BACKEND_DL)
  set(TRANSCRIBE_${option} OFF CACHE BOOL "" FORCE)
endforeach()
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(HEARTH_SPEECH_ACCELERATION "cpu" CACHE STRING "Explicit compute backend")
set(HEARTH_TARGET hearth_transcribe_cpp)
if(HEARTH_SPEECH_ACCELERATION STREQUAL "vulkan")
  set(TRANSCRIBE_VULKAN ON CACHE BOOL "" FORCE)
  set(HEARTH_TARGET hearth_transcribe_cpp_vulkan)
elseif(HEARTH_SPEECH_ACCELERATION STREQUAL "npu")
  # Generic GGML Hexagon/HTP host backend; capability detection happens in
  # libggml-hexagon (CDSP arch query for libggml-htp-v<arch>.so) at runtime.
  set(GGML_HEXAGON ON CACHE BOOL "" FORCE)
  set(GGML_HEXAGON_STUB OFF CACHE BOOL "" FORCE)
  # SDK fastrpc/worker_pool headers are selected by prebuilt lib dir; the
  # product NPU runtime is ARM64 Android only (matching the shipped ABI).
  if(NOT PREBUILT_LIB_DIR)
    set(PREBUILT_LIB_DIR "android_aarch64" CACHE STRING "" FORCE)
  endif()
  set(HEARTH_TARGET hearth_transcribe_cpp_npu)
elseif(NOT HEARTH_SPEECH_ACCELERATION STREQUAL "cpu")
  message(FATAL_ERROR "Only CPU, explicit Vulkan and explicit NPU are supported")
endif()
add_subdirectory("${TRANSCRIBE_SOURCE}" transcribe)
# Upstream uses CMAKE_SOURCE_DIR for this public include when nested.
target_include_directories(transcribe PUBLIC "${TRANSCRIBE_SOURCE}/include")
if(HEARTH_SPEECH_ACCELERATION STREQUAL "vulkan")
  target_include_directories(ggml-vulkan PRIVATE "${HEARTH_SPIRV_HEADERS}")
  # The pinned ggml-vulkan trusts VkPhysicalDeviceVulkan12Features::bufferDeviceAddress
  # and calls it through the dynamic dispatcher without checking that the device
  # actually exports the 1.2-promoted entry point. Patch a build-tree copy; the pinned
  # checkout must stay clean for staging.
  find_program(HEARTH_PATCH_TOOL patch REQUIRED)
  set(HEARTH_PATCH_DIR "${HEARTH_CPP}/../../../../scripts/speech/patches")
  set(HEARTH_BDA_PATCH "${HEARTH_PATCH_DIR}/ggml-vulkan-bda-guard.patch")
  if(NOT EXISTS "${HEARTH_BDA_PATCH}")
    message(FATAL_ERROR "Missing Vulkan BDA guard patch: ${HEARTH_BDA_PATCH}")
  endif()
  set(HEARTH_VENDOR_REL "ggml/src/ggml-vulkan")
  set(HEARTH_VENDOR_DIR "${CMAKE_BINARY_DIR}/vendored/${HEARTH_VENDOR_REL}")
  file(MAKE_DIRECTORY "${HEARTH_VENDOR_DIR}")
  foreach(HEARTH_VENDOR_FILE ggml-vulkan.cpp ggml-vulkan-buffers.cpp)
    file(REMOVE "${HEARTH_VENDOR_DIR}/${HEARTH_VENDOR_FILE}")
    configure_file("${TRANSCRIBE_SOURCE}/${HEARTH_VENDOR_REL}/${HEARTH_VENDOR_FILE}"
      "${HEARTH_VENDOR_DIR}/${HEARTH_VENDOR_FILE}" COPYONLY)
  endforeach()
  execute_process(COMMAND "${HEARTH_PATCH_TOOL}" -p1 -d "${CMAKE_BINARY_DIR}/vendored" --batch --forward -i "${HEARTH_BDA_PATCH}"
    RESULT_VARIABLE HEARTH_PATCH_RESULT OUTPUT_VARIABLE HEARTH_PATCH_OUTPUT ERROR_VARIABLE HEARTH_PATCH_ERROR)
  if(NOT HEARTH_PATCH_RESULT EQUAL 0)
    message(FATAL_ERROR "ggml-vulkan BDA guard patch failed (${HEARTH_PATCH_RESULT}): ${HEARTH_PATCH_ERROR}${HEARTH_PATCH_OUTPUT}")
  endif()
  # Fork-only spike: per-extension feature structs for devices that report core
  # Vulkan 1.1 while exposing the 1.2 capabilities through extensions.
  set(HEARTH_VK11_PATCH "${HEARTH_PATCH_DIR}/ggml-vulkan-vk11-spike.patch")
  execute_process(COMMAND "${HEARTH_PATCH_TOOL}" -p1 -d "${CMAKE_BINARY_DIR}/vendored" --batch --forward -i "${HEARTH_VK11_PATCH}"
    RESULT_VARIABLE HEARTH_VK11_RESULT OUTPUT_VARIABLE HEARTH_VK11_OUTPUT ERROR_VARIABLE HEARTH_VK11_ERROR)
  if(NOT HEARTH_VK11_RESULT EQUAL 0)
    message(FATAL_ERROR "ggml-vulkan VK 1.1 spike patch failed (${HEARTH_VK11_RESULT}): ${HEARTH_VK11_ERROR}${HEARTH_VK11_OUTPUT}")
  endif()
  target_include_directories(ggml-vulkan PRIVATE "${TRANSCRIBE_SOURCE}/${HEARTH_VENDOR_REL}")
  get_target_property(HEARTH_VULKAN_SOURCES ggml-vulkan SOURCES)
  list(FILTER HEARTH_VULKAN_SOURCES EXCLUDE REGEX "ggml-vulkan(-buffers)?\\.cpp$")
  set_property(TARGET ggml-vulkan PROPERTY SOURCES ${HEARTH_VULKAN_SOURCES}
    "${HEARTH_VENDOR_DIR}/ggml-vulkan.cpp" "${HEARTH_VENDOR_DIR}/ggml-vulkan-buffers.cpp")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(ggml-vulkan PRIVATE "-ffile-prefix-map=${HEARTH_VENDOR_DIR}=ggml/src/ggml-vulkan")
  endif()
endif()
if(HEARTH_SPEECH_ACCELERATION STREQUAL "npu")
  if(NOT DEFINED HEXAGON_SDK_ROOT OR NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
    message(FATAL_ERROR "HEXAGON_SDK_ROOT must point to the Hexagon SDK installation for NPU builds")
  endif()
  if(NOT DEFINED HEXAGON_TOOLS_ROOT OR NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
    message(FATAL_ERROR "HEXAGON_TOOLS_ROOT must point to the Hexagon Tools installation for NPU builds")
  endif()
  # The generated HTP stub records __FILE__ in diagnostics; map build/source
  # roots so the packaged plugin never embeds an absolute build path.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    foreach(HEARTH_HEX_TARGET ggml-hexagon htp_iface)
      if(TARGET ${HEARTH_HEX_TARGET})
        target_compile_options(${HEARTH_HEX_TARGET} PRIVATE
          "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
          "-ffile-prefix-map=${TRANSCRIBE_SOURCE}=transcribe.cpp")
      endif()
    endforeach()
  endif()
endif()
add_library(${HEARTH_TARGET} SHARED "${HEARTH_CPP}/speech/expansion/transcribe_cpp_backend.cpp")
if(HEARTH_SPEECH_ACCELERATION STREQUAL "npu" AND TARGET htp-v69)
  # libggml-htp-v69.so is a DSP ELF built by an ExternalProject; build it with
  # the host plugin so the skel exists next to it for staging.
  add_dependencies(${HEARTH_TARGET} htp-v69)
endif()
target_compile_definitions(${HEARTH_TARGET} PRIVATE HEARTH_TRANSCRIBE_ACCELERATION="${HEARTH_SPEECH_ACCELERATION}")
target_link_libraries(${HEARTH_TARGET} PRIVATE transcribe)
if(ANDROID)
  target_link_libraries(${HEARTH_TARGET} PRIVATE log android)
  target_link_options(${HEARTH_TARGET} PRIVATE "-Wl,-z,max-page-size=16384" "-Wl,--exclude-libs,ALL"
    "-Wl,--version-script=${HEARTH_CPP}/speech/expansion/exports.map")
elseif(APPLE)
  target_link_options(${HEARTH_TARGET} PRIVATE "-Wl,-exported_symbol,_hearth_cohere_backend_v1"
    "-Wl,-exported_symbol,_hearth_funasr_backend_v1" "-Wl,-exported_symbol,_hearth_voxtral_backend_v1")
endif()
