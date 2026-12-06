// CUDA flavour of vendors/hip.h for the CUDA build of the tier (see VENDOR.md, "CUDA build").
// The translation unit includes the CUDA shim <hip/hip_runtime.h> (src/runtime/cuda_compat) first;
// this file adds what the vendored sources take from vendors/hip.h and hipBLAS.
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <limits>

#if !defined(GUFO_CUDA)
#error "vendors/cuda.h needs the CUDA shim (src/runtime/cuda_compat) before it"
#endif

// No AMD architecture macros: every `defined(RDNA*)` / `defined(CDNA*)` branch is off, so the
// generic dp4a / wave32 paths are taken. sm_120 is warp-32.
#define GUFO_CUDA_SM120 1

// HIP's warp votes take every lane; CUDA's un-suffixed forms do not exist for sm_70+.
#define __ballot(p) __ballot_sync(0xffffffffu, (p))
#define __any(p) __any_sync(0xffffffffu, (p))
#define __all(p) __all_sync(0xffffffffu, (p))

typedef int8_t int8x4_t __attribute__((ext_vector_type(4)));
typedef uint8_t uint8x4_t __attribute__((ext_vector_type(4)));

// hipBLAS is not used by the quantized tier's CUDA entry points; these keep
// ggml_backend_hip_context (common.hpp) compiling. Every call reports "not supported".
using hipblasHandle_t = void*;
using hipblasStatus_t = int;
static constexpr hipblasStatus_t HIPBLAS_STATUS_SUCCESS = 0;
static constexpr hipblasStatus_t HIPBLAS_STATUS_NOT_INITIALIZED = 1;
static constexpr hipblasStatus_t HIPBLAS_STATUS_ALLOC_FAILED = 2;
static constexpr hipblasStatus_t HIPBLAS_STATUS_INVALID_VALUE = 3;
static constexpr hipblasStatus_t HIPBLAS_STATUS_MAPPING_ERROR = 4;
static constexpr hipblasStatus_t HIPBLAS_STATUS_EXECUTION_FAILED = 5;
static constexpr hipblasStatus_t HIPBLAS_STATUS_INTERNAL_ERROR = 6;
static constexpr hipblasStatus_t HIPBLAS_STATUS_NOT_SUPPORTED = 7;
static constexpr hipblasStatus_t HIPBLAS_STATUS_ARCH_MISMATCH = 8;
static constexpr int HIPBLAS_TF32_TENSOR_OP_MATH = 0;
static inline hipblasStatus_t hipblasCreate(hipblasHandle_t*) { return HIPBLAS_STATUS_NOT_SUPPORTED; }
static inline hipblasStatus_t hipblasSetMathMode(hipblasHandle_t, int) {
  return HIPBLAS_STATUS_NOT_SUPPORTED;
}

// v_perm_b32: result byte i = byte (sel byte i, 0-7) of the 8 bytes {hi:lo}. CUDA's __byte_perm takes
// the selector as four nibbles instead of four bytes (only selector values 0-7 occur in the tier).
static __device__ __forceinline__ uint32_t gufo_cuda_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
  const uint32_t nibbles = (sel & 7u) | (((sel >> 8) & 7u) << 4) | (((sel >> 16) & 7u) << 8) |
                           (((sel >> 24) & 7u) << 12);
  return __byte_perm(lo, hi, nibbles);
}
#define __builtin_amdgcn_perm(hi, lo, sel) gufo_cuda_perm((hi), (lo), (sel))

// __builtin_amdgcn_sudot4(a_signed, a, b_signed, b, acc, clamp): dot of four bytes of a and b
// (each signed or unsigned as flagged) added to acc. Only the unsigned-a x signed-b form is used.
static __device__ __forceinline__ int gufo_cuda_sudot4(bool a_signed, int a, bool b_signed, int b,
                                                       int acc, bool) {
  int sum = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ai = a_signed ? static_cast<int8_t>(a >> (8 * i)) : ((a >> (8 * i)) & 0xff);
    const int bi = b_signed ? static_cast<int8_t>(b >> (8 * i)) : ((b >> (8 * i)) & 0xff);
    sum += ai * bi;
  }
  return sum;
}
#define __builtin_amdgcn_sudot4(a_s, a, b_s, b, acc, clamp) \
  gufo_cuda_sudot4((a_s), (a), (b_s), (b), (acc), (clamp))
