# Server side of the CUDA expert helper (GUFO_EXPERT_CUDA=1). Included from CMakeLists.txt after cmake/CudaPlugin.cmake.
#
# With GUFO_ENABLE_CUDA=OFF (the default) this file does nothing, and expert_helper_cuda.cpp compiles to a stub that reports
# "built without CUDA support". With it ON:
#   - the qwen4exp engine links the plugin loader (gufo_cuda_host, no CUDA headers, never links libcuda) and is compiled with
#     GUFO_HAVE_CUDA_PLUGIN=1;
#   - building `gufo` also builds libgufo_cuda.so and copies it next to the executable (the loader looks there first), so
#     `gufo` and `libgufo_cuda.so` sit side by side in the build directory.
if (NOT GUFO_ENABLE_CUDA)
  return()
endif()

if (TARGET gufo_qwen_qwen4exp_engine AND TARGET gufo_cuda_host)
  target_link_libraries(gufo_qwen_qwen4exp_engine PUBLIC gufo_cuda_host)
  target_compile_definitions(gufo_qwen_qwen4exp_engine PUBLIC GUFO_HAVE_CUDA_PLUGIN=1)
  if (TARGET gufo AND TARGET gufo_cuda_plugin)
    add_dependencies(gufo gufo_cuda_plugin)
    add_custom_command(TARGET gufo POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:gufo_cuda_plugin> $<TARGET_FILE_DIR:gufo>/libgufo_cuda.so
      COMMENT "Copying libgufo_cuda.so next to gufo"
      VERBATIM)
  endif()
else()
  message(STATUS "gufo: GUFO_ENABLE_CUDA is ON but no qwen4exp engine is built; the CUDA expert helper is not available")
endif()
