// SPDX-License-Identifier: MIT
// Names of the CUDA build of the qwen4exp quantized tier. Include this INSTEAD of qwen4exp_mmq.h in
// code that links the CUDA tier: every public symbol gets a `cuda_` infix, so it cannot collide
// with the HIP build's when both are in one process, and the C++ namespace becomes
// qwen4exp_mmq_cuda. The signatures are those of qwen4exp_mmq.h (hipStream_t = cudaStream_t under
// the CUDA shim, src/runtime/cuda_compat). Generated from qwen4exp_mmq.h; keep in step with it.
#pragma once
#define qwen4exp_mmq_build_ids_maps qwen4exp_mmq_cuda_build_ids_maps
#define qwen4exp_mmq_init qwen4exp_mmq_cuda_init
#define qwen4exp_mmq_moe_gated_vec qwen4exp_mmq_cuda_moe_gated_vec
#define qwen4exp_mmq_moe_gated_vec_preq qwen4exp_mmq_cuda_moe_gated_vec_preq
#define qwen4exp_mmq_moe_vec qwen4exp_mmq_cuda_moe_vec
#define qwen4exp_mmq_q4_K_dense_vec_preq qwen4exp_mmq_cuda_q4_K_dense_vec_preq
#define qwen4exp_mmq_q4_K_moe_pair_unique qwen4exp_mmq_cuda_q4_K_moe_pair_unique
#define qwen4exp_mmq_q4_K_moe_raw qwen4exp_mmq_cuda_q4_K_moe_raw
#define qwen4exp_mmq_q4_K_sketch_vec_preq qwen4exp_mmq_cuda_q4_K_sketch_vec_preq
#define qwen4exp_mmq_q5_1_moe_raw qwen4exp_mmq_cuda_q5_1_moe_raw
#define qwen4exp_mmq_q5_K_moe_raw qwen4exp_mmq_cuda_q5_K_moe_raw
#define qwen4exp_mmq_q6_K_dense_vec_preq qwen4exp_mmq_cuda_q6_K_dense_vec_preq
#define qwen4exp_mmq_q8_0_dense qwen4exp_mmq_cuda_q8_0_dense
#define qwen4exp_mmq_q8_0_dense_vec_preq qwen4exp_mmq_cuda_q8_0_dense_vec_preq
#define qwen4exp_mmq_q8_0_moe_raw qwen4exp_mmq_cuda_q8_0_moe_raw
#define qwen4exp_mmq_q8_1_bytes qwen4exp_mmq_cuda_q8_1_bytes
#define qwen4exp_mmq_quantize_q8_1 qwen4exp_mmq_cuda_quantize_q8_1
#define qwen4exp_mmq_reserve_stream qwen4exp_mmq_cuda_reserve_stream
#define qwen4exp_mmq_scratch_bytes qwen4exp_mmq_cuda_scratch_bytes
#define qwen4exp_mmq_release_stream qwen4exp_mmq_cuda_release_stream
#define qwen4exp_mmq_routed_tile_cols_for_counts qwen4exp_mmq_cuda_routed_tile_cols_for_counts
#define qwen4exp_mmq_set_routed_max_expert_rows qwen4exp_mmq_cuda_set_routed_max_expert_rows
#define qwen4exp_mmq_set_routed_tile_cols qwen4exp_mmq_cuda_set_routed_tile_cols
#define qwen4exp_mmq qwen4exp_mmq_cuda
#pragma GCC visibility push(default)
#include "../qwen4exp_mmq.h"
#pragma GCC visibility pop
