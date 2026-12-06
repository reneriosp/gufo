// CUDA compatibility shim for Gufo's HIP sources (see docs/internal/cuda-backend-plan.md, D3).
//
// Put `-I src/runtime/cuda_compat` before every other include directory and compile as CUDA
// (clang -x cuda --cuda-gpu-arch=sm_120). `#include <hip/hip_runtime.h>` then yields the HIP names
// the engine uses, mapped onto CUDA. Real AMD headers are never included in such a TU.
//
// Everything here has internal linkage (static inline / constexpr / macros), so no symbol named
// hipXxx is exported from a plugin that is loaded next to the real HIP runtime.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#define GUFO_CUDA 1

#pragma GCC visibility push(hidden)

// ---------------------------------------------------------------------------------------------
// Types and constants
// ---------------------------------------------------------------------------------------------
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipEvent_t = cudaEvent_t;
using hipGraph_t = cudaGraph_t;
using hipGraphExec_t = cudaGraphExec_t;
using hipGraphNode_t = cudaGraphNode_t;
using hipFuncAttributes = cudaFuncAttributes;
using hipMemcpyKind = cudaMemcpyKind;
using hipStreamCaptureMode = cudaStreamCaptureMode;
using hipStreamCaptureStatus = cudaStreamCaptureStatus;
using hipDeviceptr_t = void*;
using hipHostFn_t = void (*)(void*);
using hip_bfloat16 = __nv_bfloat16;
using __hip_bfloat16 = __nv_bfloat16;
using __hip_bfloat162 = __nv_bfloat162;

#define HIP_DYNAMIC_SHARED(type, var) extern __shared__ type var[];

static constexpr hipError_t hipSuccess = cudaSuccess;
static constexpr hipError_t hipErrorInvalidValue = cudaErrorInvalidValue;
static constexpr hipError_t hipErrorOutOfMemory = cudaErrorMemoryAllocation;
static constexpr hipError_t hipErrorMemoryAllocation = cudaErrorMemoryAllocation;
static constexpr hipError_t hipErrorNotReady = cudaErrorNotReady;
static constexpr hipError_t hipErrorNotSupported = cudaErrorNotSupported;
static constexpr hipError_t hipErrorInvalidDevice = cudaErrorInvalidDevice;
static constexpr hipError_t hipErrorNoDevice = cudaErrorNoDevice;
static constexpr hipError_t hipErrorNotInitialized = cudaErrorInitializationError;
static constexpr hipError_t hipErrorInvalidHandle = cudaErrorInvalidResourceHandle;
static constexpr hipError_t hipErrorLaunchFailure = cudaErrorLaunchFailure;
static constexpr hipError_t hipErrorIllegalAddress = cudaErrorIllegalAddress;
static constexpr hipError_t hipErrorUnknown = cudaErrorUnknown;

static constexpr hipMemcpyKind hipMemcpyHostToHost = cudaMemcpyHostToHost;
static constexpr hipMemcpyKind hipMemcpyHostToDevice = cudaMemcpyHostToDevice;
static constexpr hipMemcpyKind hipMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
static constexpr hipMemcpyKind hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
static constexpr hipMemcpyKind hipMemcpyDefault = cudaMemcpyDefault;

static constexpr unsigned hipHostMallocDefault = cudaHostAllocDefault;
static constexpr unsigned hipHostMallocPortable = cudaHostAllocPortable;
static constexpr unsigned hipHostMallocMapped = cudaHostAllocMapped;
static constexpr unsigned hipHostMallocWriteCombined = cudaHostAllocWriteCombined;
// No CUDA equivalent: coherence is a property of the mapping (system-scope atomics), not a flag.
static constexpr unsigned hipHostMallocCoherent = 0;
static constexpr unsigned hipHostMallocNonCoherent = 0;

static constexpr unsigned hipHostRegisterDefault = cudaHostRegisterDefault;
static constexpr unsigned hipHostRegisterPortable = cudaHostRegisterPortable;
static constexpr unsigned hipHostRegisterMapped = cudaHostRegisterMapped;
static constexpr unsigned hipHostRegisterIoMemory = cudaHostRegisterIoMemory;
static constexpr unsigned hipHostRegisterReadOnly = cudaHostRegisterReadOnly;

static constexpr unsigned hipStreamDefault = cudaStreamDefault;
static constexpr unsigned hipStreamNonBlocking = cudaStreamNonBlocking;
static constexpr unsigned hipEventDefault = cudaEventDefault;
static constexpr unsigned hipEventBlockingSync = cudaEventBlockingSync;
static constexpr unsigned hipEventDisableTiming = cudaEventDisableTiming;
static constexpr unsigned hipEventInterprocess = cudaEventInterprocess;

static constexpr hipStreamCaptureMode hipStreamCaptureModeGlobal = cudaStreamCaptureModeGlobal;
static constexpr hipStreamCaptureMode hipStreamCaptureModeThreadLocal =
    cudaStreamCaptureModeThreadLocal;
static constexpr hipStreamCaptureMode hipStreamCaptureModeRelaxed = cudaStreamCaptureModeRelaxed;
static constexpr hipStreamCaptureStatus hipStreamCaptureStatusNone = cudaStreamCaptureStatusNone;
static constexpr hipStreamCaptureStatus hipStreamCaptureStatusActive =
    cudaStreamCaptureStatusActive;
static constexpr hipStreamCaptureStatus hipStreamCaptureStatusInvalidated =
    cudaStreamCaptureStatusInvalidated;

// The HIP attributes the engine asks for, with CUDA meaning where one exists.
enum hipDeviceAttribute_t {
  hipDeviceAttributeWallClockRate,  // kHz of the clock behind wall_clock64() (here: %globaltimer)
  hipDeviceAttributeClockRate,
  hipDeviceAttributeIntegrated,
  hipDeviceAttributePciBusId,
  hipDeviceAttributePciDeviceId,
  hipDeviceAttributePciDomainID,
  hipDeviceAttributeMultiprocessorCount,
  hipDeviceAttributeMaxSharedMemoryPerBlock,
  hipDeviceAttributeComputeCapabilityMajor,
  hipDeviceAttributeComputeCapabilityMinor,
  hipDeviceAttributeWarpSize,
  hipDeviceAttributeL2CacheSize,
  hipDeviceAttributeCanMapHostMemory,
  hipDeviceAttributeConcurrentManagedAccess,
  hipDeviceAttributeUnifiedAddressing,
};

// A subset of hipDeviceProp_t. gcnArchName holds "sm_<major><minor>" on CUDA.
struct hipDeviceProp_t {
  char name[256];
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  size_t sharedMemPerMultiprocessor;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  int major;
  int minor;
  int multiProcessorCount;
  int integrated;
  int canMapHostMemory;
  int l2CacheSize;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  char gcnArchName[256];
};

// ---------------------------------------------------------------------------------------------
// Runtime API
// ---------------------------------------------------------------------------------------------
static inline const char* hipGetErrorString(hipError_t e) { return cudaGetErrorString(e); }
static inline const char* hipGetErrorName(hipError_t e) { return cudaGetErrorName(e); }
static inline hipError_t hipGetLastError() { return cudaGetLastError(); }
static inline hipError_t hipPeekAtLastError() { return cudaPeekAtLastError(); }

static inline hipError_t hipGetDevice(int* d) { return cudaGetDevice(d); }
static inline hipError_t hipSetDevice(int d) { return cudaSetDevice(d); }
static inline hipError_t hipGetDeviceCount(int* n) { return cudaGetDeviceCount(n); }
static inline hipError_t hipDeviceSynchronize() { return cudaDeviceSynchronize(); }
static inline hipError_t hipMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  return cudaMemGetInfo(free_bytes, total_bytes);
}

static inline hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device) {
  cudaDeviceAttr a;
  switch (attr) {
    case hipDeviceAttributeWallClockRate:
      if (device < 0) return cudaErrorInvalidDevice;
      *value = 1000000;  // %globaltimer ticks in ns => 1e6 kHz
      return cudaSuccess;
    case hipDeviceAttributeClockRate: a = cudaDevAttrClockRate; break;
    case hipDeviceAttributeIntegrated: a = cudaDevAttrIntegrated; break;
    case hipDeviceAttributePciBusId: a = cudaDevAttrPciBusId; break;
    case hipDeviceAttributePciDeviceId: a = cudaDevAttrPciDeviceId; break;
    case hipDeviceAttributePciDomainID: a = cudaDevAttrPciDomainId; break;
    case hipDeviceAttributeMultiprocessorCount: a = cudaDevAttrMultiProcessorCount; break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock: a = cudaDevAttrMaxSharedMemoryPerBlock; break;
    case hipDeviceAttributeComputeCapabilityMajor: a = cudaDevAttrComputeCapabilityMajor; break;
    case hipDeviceAttributeComputeCapabilityMinor: a = cudaDevAttrComputeCapabilityMinor; break;
    case hipDeviceAttributeWarpSize: a = cudaDevAttrWarpSize; break;
    case hipDeviceAttributeL2CacheSize: a = cudaDevAttrL2CacheSize; break;
    case hipDeviceAttributeCanMapHostMemory: a = cudaDevAttrCanMapHostMemory; break;
    case hipDeviceAttributeConcurrentManagedAccess: a = cudaDevAttrConcurrentManagedAccess; break;
    case hipDeviceAttributeUnifiedAddressing: a = cudaDevAttrUnifiedAddressing; break;
    default: return cudaErrorNotSupported;
  }
  return cudaDeviceGetAttribute(value, a, device);
}

static inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int device) {
  cudaDeviceProp c{};
  const cudaError_t err = cudaGetDeviceProperties(&c, device);
  if (err != cudaSuccess) return err;
  *p = hipDeviceProp_t{};
  for (int i = 0; i < 255 && c.name[i] != 0; ++i) p->name[i] = c.name[i];
  p->totalGlobalMem = c.totalGlobalMem;
  p->sharedMemPerBlock = c.sharedMemPerBlock;
  p->sharedMemPerMultiprocessor = c.sharedMemPerMultiprocessor;
  p->regsPerBlock = c.regsPerBlock;
  p->warpSize = c.warpSize;
  p->maxThreadsPerBlock = c.maxThreadsPerBlock;
  for (int i = 0; i < 3; ++i) {
    p->maxThreadsDim[i] = c.maxThreadsDim[i];
    p->maxGridSize[i] = c.maxGridSize[i];
  }
  p->major = c.major;
  p->minor = c.minor;
  p->multiProcessorCount = c.multiProcessorCount;
  p->integrated = c.integrated;
  p->canMapHostMemory = c.canMapHostMemory;
  p->l2CacheSize = c.l2CacheSize;
  p->pciBusID = c.pciBusID;
  p->pciDeviceID = c.pciDeviceID;
  p->pciDomainID = c.pciDomainID;
  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device) == cudaSuccess)
    p->clockRate = clock_khz;
  char* o = p->gcnArchName;
  const char prefix[] = "sm_";
  for (int i = 0; i < 3; ++i) *o++ = prefix[i];
  if (c.major >= 10) *o++ = static_cast<char>('0' + c.major / 10 % 10);
  *o++ = static_cast<char>('0' + c.major % 10);
  *o++ = static_cast<char>('0' + c.minor);
  *o = 0;
  return cudaSuccess;
}

// Memory
static inline hipError_t hipMalloc(void** p, size_t n) { return cudaMalloc(p, n); }
template <typename T>
static inline hipError_t hipMalloc(T** p, size_t n) {
  return cudaMalloc(reinterpret_cast<void**>(p), n);
}
static inline hipError_t hipFree(void* p) { return cudaFree(p); }
static inline hipError_t hipMallocManaged(void** p, size_t n) { return cudaMallocManaged(p, n); }
static inline hipError_t hipHostMalloc(void** p, size_t n, unsigned flags = hipHostMallocDefault) {
  return cudaHostAlloc(p, n, flags);
}
template <typename T>
static inline hipError_t hipHostMalloc(T** p, size_t n, unsigned flags = hipHostMallocDefault) {
  return cudaHostAlloc(reinterpret_cast<void**>(p), n, flags);
}
static inline hipError_t hipHostFree(void* p) { return cudaFreeHost(p); }
static inline hipError_t hipFreeHost(void* p) { return cudaFreeHost(p); }
static inline hipError_t hipHostRegister(void* p, size_t n, unsigned flags = 0) {
  return cudaHostRegister(p, n, flags);
}
static inline hipError_t hipHostUnregister(void* p) { return cudaHostUnregister(p); }
static inline hipError_t hipHostGetDevicePointer(void** dev, void* host, unsigned flags = 0) {
  return cudaHostGetDevicePointer(dev, host, flags);
}
template <typename T>
static inline hipError_t hipHostGetDevicePointer(T** dev, void* host, unsigned flags = 0) {
  return cudaHostGetDevicePointer(reinterpret_cast<void**>(dev), host, flags);
}
static inline hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  return cudaMemcpy(dst, src, n, kind);
}
static inline hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind,
                                        hipStream_t s = nullptr) {
  return cudaMemcpyAsync(dst, src, n, kind, s);
}
static inline hipError_t hipMemset(void* p, int v, size_t n) { return cudaMemset(p, v, n); }
static inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t s = nullptr) {
  return cudaMemsetAsync(p, v, n, s);
}

static __global__ void gufo_cuda_fill32_kernel(unsigned* p, unsigned v, size_t count) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    p[i] = v;
}
// count is in 32-bit elements, as in HIP.
static inline hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, size_t count,
                                           hipStream_t s = nullptr) {
  if (count == 0) return cudaSuccess;
  size_t blocks = (count + 255) / 256;
  if (blocks > 4096) blocks = 4096;
  gufo_cuda_fill32_kernel<<<static_cast<unsigned>(blocks), 256, 0, s>>>(
      static_cast<unsigned*>(dst), static_cast<unsigned>(value), count);
  return cudaGetLastError();
}

// Streams and events
static inline hipError_t hipStreamCreate(hipStream_t* s) { return cudaStreamCreate(s); }
static inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned flags) {
  return cudaStreamCreateWithFlags(s, flags);
}
static inline hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned flags, int priority) {
  return cudaStreamCreateWithPriority(s, flags, priority);
}
static inline hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) {
  return cudaDeviceGetStreamPriorityRange(least, greatest);
}
static inline hipError_t hipStreamDestroy(hipStream_t s) { return cudaStreamDestroy(s); }
static inline hipError_t hipStreamSynchronize(hipStream_t s) { return cudaStreamSynchronize(s); }
static inline hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned flags = 0) {
  return cudaStreamWaitEvent(s, e, flags);
}
static inline hipError_t hipStreamQuery(hipStream_t s) { return cudaStreamQuery(s); }
static inline hipError_t hipEventCreate(hipEvent_t* e) { return cudaEventCreate(e); }
static inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned flags) {
  return cudaEventCreateWithFlags(e, flags);
}
static inline hipError_t hipEventRecord(hipEvent_t e, hipStream_t s = nullptr) {
  return cudaEventRecord(e, s);
}
static inline hipError_t hipEventSynchronize(hipEvent_t e) { return cudaEventSynchronize(e); }
static inline hipError_t hipEventQuery(hipEvent_t e) { return cudaEventQuery(e); }
static inline hipError_t hipEventElapsedTime(float* ms, hipEvent_t a, hipEvent_t b) {
  return cudaEventElapsedTime(ms, a, b);
}
static inline hipError_t hipEventDestroy(hipEvent_t e) { return cudaEventDestroy(e); }
static inline hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t fn, void* user) {
  return cudaLaunchHostFunc(s, fn, user);
}
template <typename F>
static inline hipError_t hipFuncGetAttributes(hipFuncAttributes* a, F* func) {
  return cudaFuncGetAttributes(a, reinterpret_cast<const void*>(func));
}
static inline hipError_t hipFuncGetAttributes(hipFuncAttributes* a, const void* func) {
  return cudaFuncGetAttributes(a, func);
}

// Graphs (straight through)
static inline hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) {
  return cudaStreamIsCapturing(s, st);
}
static inline hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) {
  return cudaStreamBeginCapture(s, mode);
}
static inline hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t* g) {
  return cudaStreamEndCapture(s, g);
}
static inline hipError_t hipGraphCreate(hipGraph_t* g, unsigned flags) {
  return cudaGraphCreate(g, flags);
}
// HIP's (errorNode, logBuffer, bufferSize) arguments are accepted and ignored.
static inline hipError_t hipGraphInstantiate(hipGraphExec_t* e, hipGraph_t g,
                                             hipGraphNode_t* = nullptr, char* = nullptr,
                                             size_t = 0) {
  return cudaGraphInstantiate(e, g, 0ULL);
}
static inline hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* e, hipGraph_t g,
                                                      unsigned long long flags = 0) {
  return cudaGraphInstantiate(e, g, flags);
}
static inline hipError_t hipGraphLaunch(hipGraphExec_t e, hipStream_t s) {
  return cudaGraphLaunch(e, s);
}
static inline hipError_t hipGraphDestroy(hipGraph_t g) { return cudaGraphDestroy(g); }
static inline hipError_t hipGraphExecDestroy(hipGraphExec_t e) { return cudaGraphExecDestroy(e); }

// Kernel launch: hipLaunchKernelGGL(kernel, grid, block, shmem, stream, args...)
#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
  kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)

// ---------------------------------------------------------------------------------------------
// Device-side helpers
// ---------------------------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) || defined(__CUDA__)
// warpSize is provided by the CUDA headers.
static __device__ __forceinline__ unsigned __lane_id() {
  unsigned l;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
static __device__ __forceinline__ unsigned long long wall_clock64() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// HIP's un-suffixed shuffles: all lanes participate. Macros, because clang's CUDA headers still
// declare the pre-Volta overloads (which have no sm_70+ lowering) and would win overload resolution.
#define __shfl(v, src, ...) __shfl_sync(0xffffffffu, (v), (src), ##__VA_ARGS__)
#define __shfl_xor(v, mask, ...) __shfl_xor_sync(0xffffffffu, (v), (mask), ##__VA_ARGS__)
#define __shfl_up(v, delta, ...) __shfl_up_sync(0xffffffffu, (v), (delta), ##__VA_ARGS__)
#define __shfl_down(v, delta, ...) __shfl_down_sync(0xffffffffu, (v), (delta), ##__VA_ARGS__)
#endif

// Scoped atomics: __hip_atomic_*(ptr, ..., order, scope) -> clang scoped atomic builtins.
#define __HIP_MEMORY_SCOPE_SINGLETHREAD __MEMORY_SCOPE_SINGLE
#define __HIP_MEMORY_SCOPE_WAVEFRONT __MEMORY_SCOPE_WRKGRP
#define __HIP_MEMORY_SCOPE_WORKGROUP __MEMORY_SCOPE_WRKGRP
#define __HIP_MEMORY_SCOPE_AGENT __MEMORY_SCOPE_DEVICE
#define __HIP_MEMORY_SCOPE_SYSTEM __MEMORY_SCOPE_SYSTEM

#define __hip_atomic_load(p, order, scope) __scoped_atomic_load_n((p), (order), (scope))
#define __hip_atomic_store(p, v, order, scope) __scoped_atomic_store_n((p), (v), (order), (scope))
#define __hip_atomic_exchange(p, v, order, scope) \
  __scoped_atomic_exchange_n((p), (v), (order), (scope))
#define __hip_atomic_fetch_add(p, v, order, scope) \
  __scoped_atomic_fetch_add((p), (v), (order), (scope))
#define __hip_atomic_fetch_sub(p, v, order, scope) \
  __scoped_atomic_fetch_sub((p), (v), (order), (scope))
#define __hip_atomic_fetch_and(p, v, order, scope) \
  __scoped_atomic_fetch_and((p), (v), (order), (scope))
#define __hip_atomic_fetch_or(p, v, order, scope) \
  __scoped_atomic_fetch_or((p), (v), (order), (scope))
#define __hip_atomic_fetch_xor(p, v, order, scope) \
  __scoped_atomic_fetch_xor((p), (v), (order), (scope))
#define __hip_atomic_fetch_min(p, v, order, scope) \
  __scoped_atomic_fetch_min((p), (v), (order), (scope))
#define __hip_atomic_fetch_max(p, v, order, scope) \
  __scoped_atomic_fetch_max((p), (v), (order), (scope))
#define __hip_atomic_compare_exchange_strong(p, expected, desired, so, fo, scope) \
  __scoped_atomic_compare_exchange_n((p), (expected), (desired), false, (so), (fo), (scope))
#define __hip_atomic_compare_exchange_weak(p, expected, desired, so, fo, scope) \
  __scoped_atomic_compare_exchange_n((p), (expected), (desired), true, (so), (fo), (scope))

// The few amdgcn builtins that have a direct meaning on NVIDIA.
#if defined(__CUDA_ARCH__) || defined(__CUDA__)
static __device__ __forceinline__ void gufo_cuda_fence(const char* scope) {
  // "" = system, "agent" = device, "workgroup"/"wavefront" = block. Order is always at least
  // as strong as requested (fence.acq_rel semantics via __threadfence*).
  if (scope == nullptr || scope[0] == 0) __threadfence_system();
  else if (scope[0] == 'a') __threadfence();
  else __threadfence_block();
}
#define __builtin_amdgcn_fence(order, scope, ...) gufo_cuda_fence(scope)
#define __builtin_amdgcn_s_sleep(n) __nanosleep(static_cast<unsigned>(n) * 32u)
#define __builtin_amdgcn_wave_barrier() __syncwarp()
#define __builtin_amdgcn_s_barrier() __syncthreads()
#define __builtin_amdgcn_sched_barrier(mask) ((void)0)
#endif

#pragma GCC visibility pop
