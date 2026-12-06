# Optional CUDA plugin (RTX 50 series, sm_120) next to the ROCm backends. Included from CMakeLists.txt.
#
# With GUFO_ENABLE_CUDA=OFF (the default) this file does nothing: no target, no language, no flag changes.
# With it ON:
#   gufo_cuda_host      static library: plugin loader + layer budget calculator (pure C++, no CUDA, never links libcuda)
#   gufo_cuda_plugin    libgufo_cuda.so, clang-CUDA, sm_120, static cudart, only gufo_cuda_plugin_entry_v1 exported
#   tests               tests/runtime/cuda (ctest label "cuda"); the GPU ones skip (exit 77) without an NVIDIA device
#
# Toolchain: clang++ in CUDA mode against a CUDA toolkit directory (no nvcc, no gcc CUDA host compiler needed).
#   GUFO_CUDA_TOOLKIT_ROOT   default /usr/local/cuda-13.3 (CUDAToolkit_ROOT is honoured when set)
#   GUFO_CUDA_CLANG          default: clang++-22 (or clang++) found on PATH
#   GUFO_CUDA_ARCH           default 120 (sm_120)
option(GUFO_ENABLE_CUDA "Build the CUDA plugin (RTX 50 series via clang-CUDA)" OFF)
if (NOT GUFO_ENABLE_CUDA)
  return()
endif()

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "GUFO_ENABLE_CUDA: the CUDA plugin is only supported on Linux")
endif()

if (DEFINED CUDAToolkit_ROOT AND NOT DEFINED GUFO_CUDA_TOOLKIT_ROOT)
  set(_gufo_cuda_default_root "${CUDAToolkit_ROOT}")
else()
  set(_gufo_cuda_default_root "/usr/local/cuda-13.3")
endif()
set(GUFO_CUDA_TOOLKIT_ROOT "${_gufo_cuda_default_root}" CACHE PATH "CUDA toolkit used by the CUDA plugin")
set(GUFO_CUDA_ARCH "120" CACHE STRING "CUDA architecture of the plugin (120 = sm_120)")
find_program(GUFO_CUDA_CLANG NAMES clang++-22 clang++ DOC "clang++ used as the CUDA compiler of the plugin")

if (NOT GUFO_CUDA_CLANG)
  message(FATAL_ERROR "GUFO_ENABLE_CUDA: clang++ (22 or newer) not found. The plugin is compiled with clang in CUDA mode; "
                      "set GUFO_CUDA_CLANG=/path/to/clang++-22.")
endif()
if (NOT EXISTS "${GUFO_CUDA_TOOLKIT_ROOT}/include/cuda_runtime.h")
  message(FATAL_ERROR "GUFO_ENABLE_CUDA: no CUDA toolkit at ${GUFO_CUDA_TOOLKIT_ROOT} (include/cuda_runtime.h missing). "
                      "Set GUFO_CUDA_TOOLKIT_ROOT.")
endif()
find_library(GUFO_CUDART_STATIC NAMES cudart_static HINTS "${GUFO_CUDA_TOOLKIT_ROOT}/lib64"
             "${GUFO_CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib" NO_DEFAULT_PATH)
if (NOT GUFO_CUDART_STATIC)
  message(FATAL_ERROR "GUFO_ENABLE_CUDA: libcudart_static.a not found under ${GUFO_CUDA_TOOLKIT_ROOT}")
endif()

# Does this clang accept the architecture? (Empty translation unit, syntax only.)
set(_gufo_cuda_probe "${CMAKE_BINARY_DIR}/CMakeFiles/gufo_cuda_probe.cu")
file(WRITE "${_gufo_cuda_probe}" "__global__ void k() {}\n")
execute_process(
  COMMAND "${GUFO_CUDA_CLANG}" -x cuda --cuda-gpu-arch=sm_${GUFO_CUDA_ARCH} --cuda-path=${GUFO_CUDA_TOOLKIT_ROOT}
          -Wno-unknown-cuda-version -fsyntax-only --cuda-host-only "${_gufo_cuda_probe}"
  RESULT_VARIABLE _gufo_cuda_rc ERROR_VARIABLE _gufo_cuda_err OUTPUT_QUIET)
if (NOT _gufo_cuda_rc EQUAL 0)
  message(FATAL_ERROR "GUFO_ENABLE_CUDA: ${GUFO_CUDA_CLANG} cannot compile CUDA for sm_${GUFO_CUDA_ARCH} against "
                      "${GUFO_CUDA_TOOLKIT_ROOT}:\n${_gufo_cuda_err}")
endif()
message(STATUS "gufo: CUDA plugin enabled (${GUFO_CUDA_CLANG}, sm_${GUFO_CUDA_ARCH}, ${GUFO_CUDA_TOOLKIT_ROOT})")

set(CMAKE_CUDA_COMPILER "${GUFO_CUDA_CLANG}")
set(CMAKE_CUDA_ARCHITECTURES "${GUFO_CUDA_ARCH}")
set(CMAKE_CUDA_RUNTIME_LIBRARY None)     # cudart_static is linked explicitly below
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --cuda-path=${GUFO_CUDA_TOOLKIT_ROOT} -Wno-unknown-cuda-version")
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

# ---- host side: loader and budget (no CUDA) ----
add_library(gufo_cuda_host STATIC
  src/runtime/cuda/plugin_loader.cpp
  src/runtime/cuda/budget.cpp)
target_include_directories(gufo_cuda_host PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(gufo_cuda_host PUBLIC ${CMAKE_DL_LIBS})
set_target_properties(gufo_cuda_host PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- the plugin ----
# Expert helper (Track E): kernels + host side, and the CUDA build of the quantized decode tier it calls
# (the HIP sources compiled through the shim in src/runtime/cuda_compat; symbols renamed qwen4exp_mmq_cuda_*).
set(GUFO_CUDA_MMQ_DIR ${CMAKE_SOURCE_DIR}/src/families/qwen/qwen4exp_mmq)
set(GUFO_CUDA_ENGINE_DIR ${CMAKE_SOURCE_DIR}/src/families/qwen/qwen4exp_engine/cuda)
add_library(gufo_cuda_plugin MODULE
  src/runtime/cuda/plugin/plugin.cu
  src/runtime/cuda/plugin/expert_helper.cu
  ${GUFO_CUDA_MMQ_DIR}/cuda/qwen4exp_mmq_cuda.cu
  # Layer stage (Track L): host code plus the ROCm engine's device kernels through the HIP->CUDA shim.
  src/runtime/cuda/plugin/layer_stage.cu
  ${GUFO_CUDA_ENGINE_DIR}/engine_kernels_core.cu
  ${GUFO_CUDA_ENGINE_DIR}/engine_kernels_gemm.cu
  ${GUFO_CUDA_ENGINE_DIR}/engine_kernels_gdn.cu
  ${GUFO_CUDA_ENGINE_DIR}/engine_kernels_attention.cu
  ${GUFO_CUDA_ENGINE_DIR}/engine_kernels_moe.cu)
set_target_properties(gufo_cuda_plugin PROPERTIES
  OUTPUT_NAME gufo_cuda PREFIX lib SUFFIX .so
  CUDA_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
# The shim directory comes first: <hip/...> must resolve to src/runtime/cuda_compat/hip.
target_include_directories(gufo_cuda_plugin PRIVATE ${CMAKE_SOURCE_DIR}/src/runtime/cuda_compat ${CMAKE_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include ${GUFO_CUDA_MMQ_DIR} ${GUFO_CUDA_MMQ_DIR}/cuda "${GUFO_CUDA_TOOLKIT_ROOT}/include"
  ${GUFO_CUDA_ENGINE_DIR}/compat ${GUFO_CUDA_ENGINE_DIR} "${GUFO_CUDA_TOOLKIT_ROOT}/include/cccl")
target_compile_definitions(gufo_cuda_plugin PRIVATE GUFO_CUDA_ENGINE=1)
# Rounding is spelled out in the kernels (explicit fma/mul/add): never contract or fast-math.
target_compile_options(gufo_cuda_plugin PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-ffp-contract=off -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument>)
target_link_libraries(gufo_cuda_plugin PRIVATE "${GUFO_CUDART_STATIC}" ${CMAKE_DL_LIBS} Threads::Threads rt)
target_link_options(gufo_cuda_plugin PRIVATE
  "LINKER:--exclude-libs,ALL"
  "LINKER:--version-script=${CMAKE_SOURCE_DIR}/src/runtime/cuda/plugin/plugin.map")
set_property(TARGET gufo_cuda_plugin APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/src/runtime/cuda/plugin/plugin.map")
install(TARGETS gufo_cuda_plugin LIBRARY DESTINATION bin)

option(GUFO_CUDA_TESTS "Build the CUDA plugin tests even when BUILD_TESTING is OFF" OFF)
if (BUILD_TESTING OR GUFO_CUDA_TESTS)
  enable_testing()
  add_subdirectory(tests/runtime/cuda)
endif()
