# The shared qwen4exp engine. Built only when a model extension links it.

# HIP-free parts: continuation layout and disk-cache identity, bench YaRN.
add_library(gufo_qwen_qwen4exp_engine_host STATIC EXCLUDE_FROM_ALL
  abliteration.cpp
  bench_yarn.cpp
  continuation_identity.cpp
  continuation_layout.cpp
  rocm/npu_xrt_runtime_policy.cpp)
target_include_directories(gufo_qwen_qwen4exp_engine_host PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine_host PUBLIC
  gufo_core
  gufo_qwen_qwen4exp_model
  gufo_qwen_text)

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_ENGINE_HIP_SOURCES
  rocm/dflash2.hip
  rocm/draft_head.hip.cpp
  rocm/expert_helper.hip.cpp
  rocm/kernels.hip.cpp
  rocm/kernels_attention.hip.cpp
  rocm/kernels_gdn.hip.cpp
  rocm/kernels_gemm.hip.cpp
  rocm/kernels_moe.hip.cpp
  rocm/w8a8_wave64.hip)
# Optional: offload part of the wide-batch dense projections to the XDNA2 NPU
# through XRT (ported from the mikealanni/gufo fork). Exactly one of the real
# engine (npu_gemm.cpp plus one platform file) or the null-object
# npu_gemm_stub.cpp is built. The engine is the XRT C++ API on both systems;
# the operating-system seam is npu_platform.hpp.
option(GUFO_ENABLE_NPU "Offload dense prefill work to the XDNA2 NPU" OFF)
set(QFN_NPU_SOURCES rocm/npu_gemm_stub.cpp)
if(ENGINE_ENABLE_HIP AND GUFO_ENABLE_NPU)
  if(WIN32)
    # Windows: pinned XRT headers and import library from a tooling checkout,
    # as in haloforge-labs/bubo cmake/Npu.cmake. NOT yet built or tested from
    # this tree.
    set(GUFO_XRT_TOOLING_ROOT ""
      CACHE PATH "Pinned CPU tooling output with XRT headers and import library")
    set(GUFO_XRT_INCLUDE_DIR
      "${GUFO_XRT_TOOLING_ROOT}/XRT/src/runtime_src/core/include"
      CACHE PATH "Pinned XRT public headers")
    set(GUFO_XRT_GENERATED_INCLUDE_DIR "${GUFO_XRT_TOOLING_ROOT}/generated"
      CACHE PATH "Tooling-generated XRT version header")
    set(GUFO_XRT_IMPORT_LIBRARY "${GUFO_XRT_TOOLING_ROOT}/bin/xrt_coreutil.lib"
      CACHE FILEPATH "Tooling-generated x64 XRT import library")
    foreach(required
        "${GUFO_XRT_INCLUDE_DIR}/xrt/xrt_bo.h"
        "${GUFO_XRT_INCLUDE_DIR}/xrt/experimental/xrt_version.h"
        "${GUFO_XRT_GENERATED_INCLUDE_DIR}/xrt/detail/version-slim.h"
        "${GUFO_XRT_IMPORT_LIBRARY}")
      if(NOT EXISTS "${required}")
        message(FATAL_ERROR "GUFO_ENABLE_NPU missing pinned tooling input: ${required}")
      endif()
    endforeach()
    find_package(Git QUIET REQUIRED)
    get_filename_component(xrt_checkout
      "${GUFO_XRT_INCLUDE_DIR}/../../../.." ABSOLUTE)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${xrt_checkout}" rev-parse HEAD
      OUTPUT_VARIABLE xrt_commit OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE xrt_rc)
    if(NOT xrt_rc EQUAL 0 OR
       NOT xrt_commit STREQUAL "15e6319be8de1e76a6150111a3861729e988fdb5")
      message(FATAL_ERROR "GUFO_ENABLE_NPU requires pinned XRT headers at 15e6319")
    endif()
    set(QFN_NPU_SOURCES rocm/npu_gemm.cpp
      rocm/npu_platform_windows.cpp)
  else()
    set(GUFO_XRT_INCLUDE_DIR "" CACHE PATH "Directory holding xrt/xrt_bo.h")
    set(GUFO_XRT_LIB_DIR "/opt/xilinx/xrt/lib" CACHE PATH "XRT runtime libraries")
    if(NOT EXISTS "${GUFO_XRT_INCLUDE_DIR}/xrt/xrt_bo.h")
      message(FATAL_ERROR "GUFO_ENABLE_NPU needs GUFO_XRT_INCLUDE_DIR with xrt/xrt_bo.h")
    endif()
    set(QFN_NPU_SOURCES rocm/npu_gemm.cpp
      rocm/npu_platform_posix.cpp)
  endif()
endif()

add_library(gufo_qwen_qwen4exp_engine STATIC EXCLUDE_FROM_ALL
  continuation_adapter.cpp
  dflash2.cpp
  drivers.cpp
  engine.cpp
  rocm/batch.cpp
  rocm/blaslt.cpp
  rocm/device_model.cpp
  rocm/executor.cpp
  rocm/executor_layers.cpp
  rocm/executor_passes.cpp
  rocm/expert_exchange.cpp
  rocm/expert_helper.cpp
  rocm/expert_helper_cuda.cpp
  rocm/expert_mailbox.cpp
  rocm/kv_swap.cpp
  ${QFN_NPU_SOURCES}
  rocm/cuda_stage.cpp
  rocm/stage_observer.cpp
  rocm/stages.cpp
  runner.cpp
  weight_source.cpp
  ${QWEN4EXP_ENGINE_HIP_SOURCES})
set_source_files_properties(${QWEN4EXP_ENGINE_HIP_SOURCES}
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(rocm/w8a8_wave64.hip
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
# The draft head quantizer keeps ggml's IEEE single-precision rounding.
set_source_files_properties(rocm/draft_head.hip.cpp
  TARGET_DIRECTORY gufo_qwen_qwen4exp_engine
  PROPERTIES COMPILE_OPTIONS
  "${GUFO_CLANG_OPTION}-fno-fast-math;${GUFO_CLANG_OPTION}-ffp-contract=off")
set_target_properties(gufo_qwen_qwen4exp_engine PROPERTIES
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(gufo_qwen_qwen4exp_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_engine SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_include_directories(gufo_qwen_qwen4exp_engine PUBLIC
  ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC
  gufo_qwen_qwen4exp_engine_host
  gufo_qwen_qwen4exp_kernels
  gufo_qwen_qwen4exp_mmq
  gufo_qwen_qwen4exp_model
  gufo_qwen_kernels
  gufo_qwen_vision
  gufo_qwen_text
  gufo_qwen_draft_vocab
  gufo_qwen_hip_common
  gufo_cache_hip
  gufo_compare
  hip::host
  roc::hipblas
  roc::hipblaslt)

  if(GUFO_ENABLE_NPU)
    if(WIN32)
      target_include_directories(gufo_qwen_qwen4exp_engine SYSTEM PRIVATE
        ${GUFO_XRT_GENERATED_INCLUDE_DIR} ${GUFO_XRT_INCLUDE_DIR})
      # The XRT class layouts must match the pinned runtime.
      target_compile_definitions(gufo_qwen_qwen4exp_engine PUBLIC
        GUFO_NPU=1 _ITERATOR_DEBUG_LEVEL=0)
      # A loadable module can take only imported targets (cmake/GufoExtension.cmake).
      if(NOT TARGET gufo_xrt_coreutil)
        add_library(gufo_xrt_coreutil STATIC IMPORTED GLOBAL)
        set_target_properties(gufo_xrt_coreutil PROPERTIES
          IMPORTED_LOCATION "${GUFO_XRT_IMPORT_LIBRARY}"
          INTERFACE_LINK_LIBRARIES "delayimp;bcrypt;version")
      endif()
      target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC gufo_xrt_coreutil)
      # xrt_coreutil.dll is loaded by npu_platform::EnsureRuntime only after
      # its identity is verified.
      target_link_options(gufo_qwen_qwen4exp_engine PUBLIC
        "LINKER:/DELAYLOAD:xrt_coreutil.dll" "LINKER:/DELAY:UNLOAD")
    else()
      target_include_directories(gufo_qwen_qwen4exp_engine PRIVATE ${GUFO_XRT_INCLUDE_DIR})
      target_compile_definitions(gufo_qwen_qwen4exp_engine PUBLIC GUFO_NPU=1)
      # A loadable module can take only imported targets (cmake/GufoExtension.cmake).
      if(NOT TARGET gufo_xrt_coreutil)
        add_library(gufo_xrt_coreutil SHARED IMPORTED GLOBAL)
        set_target_properties(gufo_xrt_coreutil PROPERTIES
          IMPORTED_LOCATION "${GUFO_XRT_LIB_DIR}/libxrt_coreutil.so.2")
      endif()
      if(NOT TARGET gufo_xrt_core)
        add_library(gufo_xrt_core SHARED IMPORTED GLOBAL)
        set_target_properties(gufo_xrt_core PROPERTIES
          IMPORTED_LOCATION "${GUFO_XRT_LIB_DIR}/libxrt_core.so.2")
      endif()
      target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC
        gufo_xrt_coreutil gufo_xrt_core)
    endif()
  endif()
