// SPDX-License-Identifier: MIT
// Included first by every CUDA engine-kernel TU: the HIP->CUDA shim plus the engine-specific CUDA helpers.
#pragma once
#include <hip/hip_runtime.h>  // the CUDA shim; defines GUFO_CUDA

// The quantized-row helpers in hip_common/quant_ops.hpp are compiled when this is set (CMake
// defines it for HIP targets).
#ifndef ENGINE_ENABLE_HIP
#define ENGINE_ENABLE_HIP 1
#endif

#include <bit>
#include <cstring>
#include <type_traits>

// Device globals ("symbols") used by the launchers.
#define HIP_SYMBOL(s) (s)
template <typename T>
static inline hipError_t hipMemcpyToSymbolAsync(const T& symbol, const void* src, size_t n,
                                                size_t offset, hipMemcpyKind kind,
                                                hipStream_t s = nullptr) {
  return cudaMemcpyToSymbolAsync(symbol, src, n, offset, kind, s);
}
template <typename T>
static inline hipError_t hipMemcpyFromSymbol(void* dst, const T& symbol, size_t n,
                                             size_t offset = 0,
                                             hipMemcpyKind kind = hipMemcpyDeviceToHost) {
  return cudaMemcpyFromSymbol(dst, symbol, n, offset, kind);
}

// ---------------------------------------------------------------------------------------------
// AMD builtins used by the engine's device code that have a direct NVIDIA equivalent. Everything
// is a macro or an inline function so the shared sources stay unchanged. Builtins with no clean
// equivalent are guarded at their use (`#if defined(GUFO_CUDA)`), see docs/internal/cuda-engine-kernels.md.
// ---------------------------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) || defined(__CUDA__)
// v_perm_b32(S0, S1, sel): result byte i = byte sel[i] of the 8-byte value {S0 (bytes 4-7), S1 (bytes 0-3)}.
// PRMT(x = S1, y = S0, nibbles). Only selector bytes 0..7 are supported (the engine uses no constants).
static __device__ __forceinline__ unsigned gufo_cuda_perm(unsigned s0, unsigned s1, unsigned sel) {
  const unsigned nib = (sel & 0xFu) | ((sel >> 8 & 0xFu) << 4) | ((sel >> 16 & 0xFu) << 8) |
                       ((sel >> 24 & 0xFu) << 12);
  return __byte_perm(s1, s0, nib);
}
#define __builtin_amdgcn_perm(s0, s1, sel) \
  gufo_cuda_perm(static_cast<unsigned>(s0), static_cast<unsigned>(s1), static_cast<unsigned>(sel))

// readfirstlane on a wave-uniform value: lane 0 (all 32 lanes are always active in these kernels).
#define __builtin_amdgcn_readfirstlane(v) __shfl_sync(0xffffffffu, (v), 0)

// DPP quad_perm(1,0,3,2) (0xB1) = exchange with lane ^ 1. Only that control is used outside the
// `__gfx1151__` guards.
#define __builtin_amdgcn_mov_dpp(v, ctrl, rm, bm, bc) __shfl_xor_sync(0xffffffffu, (v), 1)

// v_dot4_i32_iu8 with both operands signed (the engine only calls it with sign flags true) -> dp4a.
template <typename A, typename B>
static __device__ __forceinline__ int gufo_cuda_sudot4(A a, B b, int c) {
  static_assert(sizeof(A) == 4 && sizeof(B) == 4);
  return __dp4a(__builtin_bit_cast(int, a), __builtin_bit_cast(int, b), c);
}
#define __builtin_amdgcn_sudot4(sa, a, sb, b, c, clamp) gufo_cuda_sudot4((a), (b), (c))

// readlane(v, l) with a lane that is the same for all lanes: broadcast from lane l.
#define __builtin_amdgcn_readlane(v, l) __shfl_sync(0xffffffffu, (v), (l))

// __ballot: wave32 on gfx11/12, a warp here; the engine widens it to 64 bits itself.
#define __ballot(p) static_cast<unsigned long long>(__ballot_sync(0xffffffffu, (p)))
#endif

// CUDA's __half2 / __nv_bfloat162 have user-provided special members, so clang refuses
// __builtin_bit_cast to or from them. Route every bit_cast through a helper that falls back to a
// byte copy for such types (identical result; the types are plain 32-bit pairs).
namespace gufo_cuda_detail {
template <typename To, typename From>
__host__ __device__ constexpr To BitCast(const From& from) {
  static_assert(sizeof(To) == sizeof(From));
  if constexpr (std::is_trivially_copyable_v<To> && std::is_trivially_copyable_v<From>) {
    return __builtin_bit_cast(To, from);
  } else {
    To to;
    __builtin_memcpy(static_cast<void*>(&to), static_cast<const void*>(&from), sizeof(To));
    return to;
  }
}
}  // namespace gufo_cuda_detail
#define __builtin_bit_cast(T, ...) ::gufo_cuda_detail::BitCast<T>(__VA_ARGS__)

// Kernel launch: the shim's hipLaunchKernelGGL plus, for dynamic shared memory above 48 KiB, the
// cudaFuncSetAttribute(MaxDynamicSharedMemorySize) the driver requires (see GUFO_SHARED_ARRAY in
// src/families/qwen/hip_common/gufo_portable.hpp). `kernel` may be a function, an instantiation or a
// runtime function pointer. The attribute call is skipped unless more than 48 KiB is requested, and
// then made once per (thread, kernel, size) -- it is not a stream operation, so it is also legal
// while a graph is being captured.
#include <vector>
template <typename K>
static inline void gufo_cuda_prepare_launch(K kernel, size_t dynamic_bytes) {
  if (dynamic_bytes <= 49152) return;
  struct Done { const void* fn; size_t bytes; };
  static thread_local std::vector<Done> done;
  const void* fn = reinterpret_cast<const void*>(kernel);
  for (const Done& d : done)
    if (d.fn == fn && d.bytes >= dynamic_bytes) return;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(dynamic_bytes)) == cudaSuccess)
    done.push_back({fn, dynamic_bytes});
  // On failure the launch below reports the error (invalid argument).
}
#undef hipLaunchKernelGGL
#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
  (gufo_cuda_prepare_launch((kernel), (shmem)), kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__))
