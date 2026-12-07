#ifndef GUFO_FAMILIES_QWEN_HIP_COMMON_GUFO_PORTABLE_HPP_
#define GUFO_FAMILIES_QWEN_HIP_COMMON_GUFO_PORTABLE_HPP_

// Portability helpers for device code that is shared by the ROCm build and the CUDA (sm_120) build.
// An empty asm with a read-write register operand makes the value "materialized": the compiler
// cannot fold arithmetic before and after it. On AMD the constraint letter is "v" (a VGPR); on
// NVIDIA it is "f" (float) / "r" (32-bit integer). The ROCm expansion is the original statement.

#if defined(GUFO_CUDA)
template <typename T>
__device__ __forceinline__ void GufoPin(T& v) {
  if constexpr (__is_same(T, float)) {
    asm volatile("" : "+f"(v));
  } else if constexpr (sizeof(T) == 4) {
    asm volatile("" : "+r"(v));
  } else {
    // A float vector (ext_vector / vector_size): pin each element.
    static_assert(sizeof(T) % 4 == 0);
    for (unsigned i = 0; i < sizeof(T) / 4; ++i) {
      float e = v[i];
      asm volatile("" : "+f"(e));
      v[i] = e;
    }
  }
}
template <typename T>
__device__ __forceinline__ void GufoKeep(const T& v) {
  if constexpr (__is_same(T, float)) {
    asm volatile("" : : "f"(v));
  } else {
    asm volatile("" : : "r"(v));
  }
}
#define GUFO_PIN(a) GufoPin(a)
#define GUFO_PIN2(a, b) (GufoPin(a), GufoPin(b))
#define GUFO_PIN4(a, b, c, d) (GufoPin(a), GufoPin(b), GufoPin(c), GufoPin(d))
#define GUFO_KEEP(a) GufoKeep(a)
#else
#define GUFO_PIN(a) asm volatile("" : "+v"(a))
#define GUFO_PIN2(a, b) asm volatile("" : "+v"(a), "+v"(b))
#define GUFO_PIN4(a, b, c, d) asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d))
#define GUFO_KEEP(a) asm volatile("" : : "v"(a))
#endif

// ---------------------------------------------------------------------------------------------
// Large static shared memory. NVIDIA allows 48 KiB of *static* __shared__ per block; sm_120 allows
// up to 99 KiB, but only as dynamic shared memory (cudaFuncAttributeMaxDynamicSharedMemorySize).
//
//   GUFO_SHARED_ARRAY(T, name, N)   declares `name` as T (&)[N] (sizeof(name) is the whole array).
//       ROCm: the original `__shared__ __attribute__((aligned(16))) T name[N]` (textually).
//       CUDA: a static array when it fits in 48 KiB, else a view of the dynamic shared memory
//             (the launch must pass >= sizeof(T)*N bytes: GUFO_DYN_SMEM(bytes); the kernel traps
//             if it does not, so a missing launch argument cannot silently corrupt memory).
//   GUFO_DYN_SMEM(bytes)            the launch's dynamic shared-memory argument: 0 on ROCm; `bytes`
//       on CUDA when it exceeds 48 KiB, else 0. The CUDA launch macro (engine_cuda_prelude.h)
//       raises the kernel's MaxDynamicSharedMemorySize attribute once per instantiation.
// ---------------------------------------------------------------------------------------------
#if defined(GUFO_CUDA)
#define GUFO_STATIC_SMEM_MAX 49152
template <unsigned long long kBytes>
__device__ __forceinline__ void* GufoSharedBase(void* static_storage) {
  if constexpr (kBytes <= GUFO_STATIC_SMEM_MAX) {
    return static_storage;
  } else {
    extern __shared__ __attribute__((aligned(16))) unsigned char gufo_dynamic_smem[];
    unsigned have;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(have));
    if (have < kBytes) __trap();
    return gufo_dynamic_smem;
  }
}
#define GUFO_SHARED_ARRAY(T, name, N)                                                             \
  __shared__ __attribute__((aligned(16))) T name##_static_[(sizeof(T) * (N) <= GUFO_STATIC_SMEM_MAX) ? (N) : 1]; \
  T(&name)[N] = *reinterpret_cast<T(*)[N]>(GufoSharedBase<sizeof(T) * (N)>(name##_static_))
#define GUFO_DYN_SMEM(bytes) ((bytes) > GUFO_STATIC_SMEM_MAX ? (bytes) : 0)
// NVPTX does not inline the kernels' big stage lambdas, which forces everything they capture by
// reference (the accumulators, the staging registers) into local memory: force it.
#define GUFO_INLINE_LAMBDA __attribute__((always_inline))
#else
#define GUFO_INLINE_LAMBDA
#define GUFO_SHARED_ARRAY(T, name, N) __shared__ __attribute__((aligned(16))) T name[N]
#define GUFO_DYN_SMEM(bytes) 0
#endif

#endif  // GUFO_FAMILIES_QWEN_HIP_COMMON_GUFO_PORTABLE_HPP_
