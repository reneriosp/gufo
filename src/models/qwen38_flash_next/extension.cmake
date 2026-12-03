# Qwen3.8-Flash-Next model extension.

gufo_extension_target(
  NAME gufo_qwen38_flash_next
  SOURCES
    config.cpp
    continuation_layout.cpp
    ngram.cpp
    rope_scaling.cpp
    weights.cpp
    abliteration.cpp
    bench_yarn.cpp
    probe.cpp
    continuation_identity.cpp
    kernels/rocm/npu_xrt_runtime_policy.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    Threads::Threads
)

if(TARGET gufo_qwen38_flash_next)
  target_include_directories(gufo_qwen38_flash_next PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
# Extensions that list qwen38_flash_next in `depends` link these: the host
# library (config, weights, probes) and, in HIP builds, the runtime.
# Dependents should include only the experimental public headers under
# include/gufo/ext/families/qwen/models/flash_next/ (SURFACE, from
# gufo_ext_runtime). TODO: export a narrower include set than
# ${PROJECT_SOURCE_DIR}. An export is an ALIAS of the implementation target,
# whose PUBLIC root the in-tree tests and kernels rely on, so narrowing needs
# a separate interface target; until then dependents also see private Gufo
# headers through these exports.
gufo_extension_export(TARGET gufo_qwen38_flash_next NAME qwen38_flash_next)

add_library(gufo_qwen38_flash_next_reference STATIC EXCLUDE_FROM_ALL
  ${GUFO_EXTENSION_BUILD_ROOT}/cpu_ops.cpp
  ${GUFO_EXTENSION_BUILD_ROOT}/reference.cpp)
target_include_directories(gufo_qwen38_flash_next_reference PUBLIC
  ${PROJECT_SOURCE_DIR}
  ${GUFO_EXTENSION_BUILD_ROOT}
)
target_link_libraries(gufo_qwen38_flash_next_reference PUBLIC
  gufo_qwen38_flash_next)
set_source_files_properties(
  ${GUFO_EXTENSION_BUILD_ROOT}/cpu_ops.cpp
  ${GUFO_EXTENSION_BUILD_ROOT}/reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  set(QFN_ROCM_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm")
  set(QFN_MMQ_DIR "${QFN_ROCM_DIR}/mmq")

  set(QFN_MMQ_SOURCES
    ${QFN_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
    ${QFN_MMQ_DIR}/qfn_mmq.hip.cpp
    ${QFN_MMQ_DIR}/mmid.hip.cpp
    ${QFN_MMQ_DIR}/mmvq.hip.cpp
    ${QFN_MMQ_DIR}/moe_wave32.hip.cpp
    ${QFN_MMQ_DIR}/quantize.hip.cpp)

  add_library(gufo_qwen38_flash_next_mmq STATIC ${QFN_MMQ_SOURCES})
  set_source_files_properties(${QFN_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(gufo_qwen38_flash_next_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_qwen38_flash_next_mmq PRIVATE
    GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)
  target_compile_options(gufo_qwen38_flash_next_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen38_flash_next_mmq SYSTEM PUBLIC ${QFN_MMQ_DIR})
  target_link_libraries(gufo_qwen38_flash_next_mmq PUBLIC hip::host roc::hipblas)
endif()

# Optional: offload part of the wide-batch dense projections to the XDNA2 NPU
# through XRT (ported from the mikealanni/gufo fork). Exactly one of the real
# engine (npu_gemm.cpp plus one platform file) or the null-object
# npu_gemm_stub.cpp is built. The engine is the XRT C++ API on both systems;
# the operating-system seam is npu_platform.hpp.
option(GUFO_ENABLE_NPU "Offload dense prefill work to the XDNA2 NPU" OFF)
set(QFN_NPU_SOURCES kernels/rocm/npu_gemm_stub.cpp)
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
    set(QFN_NPU_SOURCES kernels/rocm/npu_gemm.cpp
      kernels/rocm/npu_platform_windows.cpp)
  else()
    set(GUFO_XRT_INCLUDE_DIR "" CACHE PATH "Directory holding xrt/xrt_bo.h")
    set(GUFO_XRT_LIB_DIR "/opt/xilinx/xrt/lib" CACHE PATH "XRT runtime libraries")
    if(NOT EXISTS "${GUFO_XRT_INCLUDE_DIR}/xrt/xrt_bo.h")
      message(FATAL_ERROR "GUFO_ENABLE_NPU needs GUFO_XRT_INCLUDE_DIR with xrt/xrt_bo.h")
    endif()
    set(QFN_NPU_SOURCES kernels/rocm/npu_gemm.cpp
      kernels/rocm/npu_platform_posix.cpp)
  endif()
endif()

gufo_extension_target(
  NAME gufo_qwen38_flash_next_hip
  SOURCES
    continuation_adapter.cpp
    kernels/rocm/blaslt.cpp
    kernels/rocm/device_model.cpp
    kernels/rocm/executor.cpp
    kernels/rocm/kv_swap.cpp
    kernels/rocm/expert_helper.cpp
    kernels/rocm/batch.cpp
    ${QFN_NPU_SOURCES}
    kernels/rocm/stages.cpp
    weight_source.cpp
    dflash2.cpp
    engine.cpp
    runner.cpp
    drivers.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_qwen38_flash_next
    gufo_cache_hip
    gufo::qwen_family
    gufo_qwen38_flash_next_mmq
    gufo_compare
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_qwen38_flash_next_hip)
  set(QFN_ROCM_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm")
  gufo_extension_hip_sources(gufo_qwen38_flash_next_hip
    SOURCES
      kernels/rocm/kernels.hip.cpp
      kernels/rocm/draft_head.hip.cpp
      kernels/rocm/expert_helper.hip.cpp
      kernels/rocm/w8a8_wave64.hip
      kernels/rocm/dflash2.hip
  )
  set_source_files_properties(${QFN_ROCM_DIR}/w8a8_wave64.hip
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  # The draft head quantizer keeps ggml's IEEE single-precision rounding.
  set_source_files_properties(${QFN_ROCM_DIR}/draft_head.hip.cpp
    PROPERTIES COMPILE_OPTIONS "${GUFO_CLANG_OPTION}-fno-fast-math;${GUFO_CLANG_OPTION}-ffp-contract=off")
  target_compile_definitions(gufo_qwen38_flash_next_hip PRIVATE QFN_ROCM_BUILD=1)
  if(GUFO_ENABLE_NPU)
    if(WIN32)
      target_include_directories(gufo_qwen38_flash_next_hip SYSTEM PRIVATE
        ${GUFO_XRT_GENERATED_INCLUDE_DIR} ${GUFO_XRT_INCLUDE_DIR})
      # The XRT class layouts must match the pinned runtime.
      target_compile_definitions(gufo_qwen38_flash_next_hip PUBLIC
        GUFO_NPU=1 _ITERATOR_DEBUG_LEVEL=0)
      # A loadable module can take only imported targets (cmake/GufoExtension.cmake).
      if(NOT TARGET gufo_xrt_coreutil)
        add_library(gufo_xrt_coreutil STATIC IMPORTED GLOBAL)
        set_target_properties(gufo_xrt_coreutil PROPERTIES
          IMPORTED_LOCATION "${GUFO_XRT_IMPORT_LIBRARY}"
          INTERFACE_LINK_LIBRARIES "delayimp;bcrypt;version")
      endif()
      target_link_libraries(gufo_qwen38_flash_next_hip PUBLIC gufo_xrt_coreutil)
      # xrt_coreutil.dll is loaded by npu_platform::EnsureRuntime only after
      # its identity is verified.
      target_link_options(gufo_qwen38_flash_next_hip PUBLIC
        "LINKER:/DELAYLOAD:xrt_coreutil.dll" "LINKER:/DELAY:UNLOAD")
    else()
      target_include_directories(gufo_qwen38_flash_next_hip PRIVATE ${GUFO_XRT_INCLUDE_DIR})
      target_compile_definitions(gufo_qwen38_flash_next_hip PUBLIC GUFO_NPU=1)
      # A loadable module can take only imported targets (cmake/GufoExtension.cmake).
      foreach(xrt_lib coreutil core)
        if(NOT TARGET gufo_xrt_${xrt_lib})
          add_library(gufo_xrt_${xrt_lib} SHARED IMPORTED GLOBAL)
          set_target_properties(gufo_xrt_${xrt_lib} PROPERTIES
            IMPORTED_LOCATION "${GUFO_XRT_LIB_DIR}/libxrt_${xrt_lib}.so.2")
        endif()
      endforeach()
      target_link_libraries(gufo_qwen38_flash_next_hip PUBLIC
        gufo_xrt_coreutil gufo_xrt_core)
    endif()
  endif()
  target_compile_options(gufo_qwen38_flash_next_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen38_flash_next_hip SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_include_directories(gufo_qwen38_flash_next_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
gufo_extension_export(TARGET gufo_qwen38_flash_next_hip NAME qwen38_flash_next_hip)
