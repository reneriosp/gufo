# CUDA plugin tests. Added from cmake/CudaPlugin.cmake only when GUFO_ENABLE_CUDA is ON.
# CPU-only: cuda_budget_test, cuda_plugin_util_test, cuda_loader_test (fake plugin), cuda_isolation_test (real plugin
# loaded but never initialised). GPU: cuda_plugin_test (skips with exit 77 when no NVIDIA device is visible).
set(_cuda_test_flags -UNDEBUG)

add_executable(cuda_budget_test budget_test.cpp)
target_link_libraries(cuda_budget_test PRIVATE gufo_cuda_host)
add_executable(cuda_memory_plan_test memory_plan_test.cpp)
target_include_directories(cuda_memory_plan_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(cuda_plugin_util_test plugin_util_test.cpp)
target_include_directories(cuda_plugin_util_test PRIVATE ${CMAKE_SOURCE_DIR})

add_library(gufo_cuda_fake_plugin MODULE fake_plugin.cpp)
set_target_properties(gufo_cuda_fake_plugin PROPERTIES OUTPUT_NAME gufo_cuda_fake PREFIX lib)
target_include_directories(gufo_cuda_fake_plugin PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_library(gufo_cuda_fake_noentry MODULE fake_noentry.cpp)
set_target_properties(gufo_cuda_fake_noentry PROPERTIES OUTPUT_NAME gufo_cuda_fake_noentry PREFIX lib)

add_executable(cuda_loader_test loader_test.cpp)
target_link_libraries(cuda_loader_test PRIVATE gufo_cuda_host)
target_compile_definitions(cuda_loader_test PRIVATE
  FAKE_PLUGIN_PATH="$<TARGET_FILE:gufo_cuda_fake_plugin>" FAKE_NOENTRY_PATH="$<TARGET_FILE:gufo_cuda_fake_noentry>")
add_dependencies(cuda_loader_test gufo_cuda_fake_plugin gufo_cuda_fake_noentry)

add_executable(cuda_isolation_test isolation_test.cpp)
target_include_directories(cuda_isolation_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cuda_isolation_test PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(cuda_isolation_test PROPERTIES ENABLE_EXPORTS ON)  # -rdynamic: the host symbol is globally visible
target_compile_definitions(cuda_isolation_test PRIVATE PLUGIN_PATH="$<TARGET_FILE:gufo_cuda_plugin>")
add_dependencies(cuda_isolation_test gufo_cuda_plugin)

add_executable(cuda_plugin_test plugin_test.cpp)
target_link_libraries(cuda_plugin_test PRIVATE gufo_cuda_host)
target_compile_definitions(cuda_plugin_test PRIVATE PLUGIN_PATH="$<TARGET_FILE:gufo_cuda_plugin>")
add_dependencies(cuda_plugin_test gufo_cuda_plugin)

foreach(t cuda_budget_test cuda_memory_plan_test cuda_plugin_util_test cuda_loader_test cuda_isolation_test cuda_plugin_test)
  target_compile_options(${t} PRIVATE -UNDEBUG)
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES LABELS "cpu;cuda" TIMEOUT 60)
endforeach()
set_tests_properties(cuda_plugin_test PROPERTIES LABELS "gpu;cuda;sm120" SKIP_RETURN_CODE 77)

# GPU test of the CUDA expert helper (plays the main device from the CPU; skips with exit 77 without an NVIDIA device).
add_executable(cuda_expert_helper_test cuda_expert_helper_test.cpp)
target_include_directories(cuda_expert_helper_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cuda_expert_helper_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
target_compile_options(cuda_expert_helper_test PRIVATE -UNDEBUG)
add_dependencies(cuda_expert_helper_test gufo_cuda_plugin)
add_test(NAME cuda_expert_helper_test COMMAND cuda_expert_helper_test)
set_tests_properties(cuda_expert_helper_test PROPERTIES LABELS "gpu;cuda;sm120" SKIP_RETURN_CODE 77 TIMEOUT 600
  ENVIRONMENT "PLUGIN_PATH=$<TARGET_FILE:gufo_cuda_plugin>")

# GPU test of the CUDA layer stage (Track L): creation errors, sessions, rollback bookkeeping, both layer kinds with zero
# weights (skips with exit 77 without an NVIDIA device).
add_executable(cuda_layer_stage_test cuda_layer_stage_test.cpp)
target_include_directories(cuda_layer_stage_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cuda_layer_stage_test PRIVATE gufo_cuda_host)
target_compile_options(cuda_layer_stage_test PRIVATE -UNDEBUG)
target_compile_definitions(cuda_layer_stage_test PRIVATE PLUGIN_PATH="$<TARGET_FILE:gufo_cuda_plugin>")
add_dependencies(cuda_layer_stage_test gufo_cuda_plugin)
add_test(NAME cuda_layer_stage_test COMMAND cuda_layer_stage_test)
set_tests_properties(cuda_layer_stage_test PROPERTIES LABELS "gpu;cuda;sm120" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(cuda_layer_stage_wide_test cuda_layer_stage_wide_test.cpp)
target_include_directories(cuda_layer_stage_wide_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cuda_layer_stage_wide_test PRIVATE gufo_cuda_host)
target_compile_options(cuda_layer_stage_wide_test PRIVATE -UNDEBUG)
target_compile_definitions(cuda_layer_stage_wide_test PRIVATE PLUGIN_PATH="$<TARGET_FILE:gufo_cuda_plugin>")
add_dependencies(cuda_layer_stage_wide_test gufo_cuda_plugin)
add_test(NAME cuda_layer_stage_wide_test COMMAND cuda_layer_stage_wide_test)
set_tests_properties(cuda_layer_stage_wide_test PROPERTIES LABELS "gpu;cuda;sm120" SKIP_RETURN_CODE 77 TIMEOUT 900)
