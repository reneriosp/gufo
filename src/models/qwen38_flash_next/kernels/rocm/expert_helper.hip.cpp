// Kernels of the expert split (expert_helper.hpp): the request/answer
// handshake through pinned host memory and the row exchange around it.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/qwen38_flash_next/kernels/rocm/expert_helper_kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm::expert_helper {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kExchangeBlocks = 8;

__device__ __forceinline__ std::uint32_t LoadAcquire(const std::uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void AddRelease(std::uint32_t* p) {
  __hip_atomic_fetch_add(p, 1U, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/// Records the first layer whose wait timed out.
__device__ __forceinline__ void RaiseFault(std::uint32_t* fault,
                                           std::uint32_t layer) {
  std::uint32_t expected = 0;
  __hip_atomic_compare_exchange_strong(fault, &expected, layer + 1,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
}

/// Spins until `ready()` or the timeout; returns false on a timeout, or at
/// once when an earlier wait in this pass has already timed out (`fault`).
template<typename Ready>
__device__ bool Spin(Ready ready, const std::uint32_t* fault,
                     std::uint64_t timeout_ticks) {
  const std::uint64_t start = wall_clock64();
  while (!ready()) {
    if (wall_clock64() - start > timeout_ticks ||
        __hip_atomic_load(fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
            0)
      return false;
    __builtin_amdgcn_s_sleep(1);
  }
  return true;
}

__global__ void PostKernel(const float* x, const std::int32_t* ids,
                           const float* weights, const std::int32_t* map,
                           std::int32_t* ids_cold, float* mailbox,
                           std::uint32_t* requests, std::uint32_t* picks,
                           std::uint32_t* arrived, std::uint32_t n,
                           std::uint32_t hidden, std::uint32_t used) {
  float* mx = mailbox;
  auto* mids = reinterpret_cast<std::int32_t*>(mx + std::size_t{n} * hidden);
  auto* mw = reinterpret_cast<float*>(mids + std::size_t{n} * used);
  const std::uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t i = t0; i < n * hidden; i += stride)
    mx[i] = x[i];
  for (std::uint32_t i = t0; i < n * used; i += stride) {
    const std::int32_t e = ids[i];
    mids[i] = e;
    mw[i] = weights[i];
    ids_cold[i] = e >= 0 && map[e] >= 0 ? -1 : e;
    if (e >= 0)
      atomicAdd(picks + e, 1U);  // how often each expert is picked in decode
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    // The last block to finish publishes the request.
    const std::uint32_t before = atomicAdd(arrived, 1U);
    if (before == gridDim.x - 1) {
      *arrived = 0;
      __threadfence();
      AddRelease(requests);
    }
  }
}

__global__ void WaitAddKernel(float* out, const float* partial,
                              const std::uint32_t* requests,
                              const std::uint32_t* answers,
                              std::uint32_t* fault, unsigned long long* waited,
                              std::uint32_t layer, std::uint32_t n,
                              std::uint32_t hidden,
                              std::uint64_t timeout_ticks) {
  __shared__ bool ok;
  if (threadIdx.x == 0) {
    const std::uint64_t begun = wall_clock64();
    const std::uint32_t target = LoadAcquire(requests);
    ok = Spin(
        [&] {
          return static_cast<std::int32_t>(LoadAcquire(answers) - target) >= 0;
        },
        fault, timeout_ticks);
    if (!ok)
      RaiseFault(fault, layer);
    if (blockIdx.x == 0)
      atomicAdd(waited,
                static_cast<unsigned long long>(wall_clock64() - begun));
  }
  __syncthreads();
  if (!ok)
    return;
  const std::uint32_t total = n * hidden;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x)
    out[i] += partial[i];
}

__global__ void BeginKernel(const float* mailbox, const std::uint32_t* requests,
                            const std::uint32_t* answers, std::uint32_t* fault,
                            const std::int32_t* map, float* x,
                            std::int32_t* ids_hot, float* weights,
                            std::uint32_t layer, std::uint32_t n,
                            std::uint32_t hidden, std::uint32_t used,
                            std::uint32_t experts,
                            std::uint64_t timeout_ticks) {
  __shared__ bool ok;
  if (threadIdx.x == 0) {
    const std::uint32_t target = LoadAcquire(answers) + 1;
    ok = Spin(
        [&] {
          return static_cast<std::int32_t>(LoadAcquire(requests) - target) >= 0;
        },
        fault, timeout_ticks);
    if (!ok)
      RaiseFault(fault, layer);
  }
  __syncthreads();
  const std::uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const float* mx = mailbox;
  const auto* mids =
      reinterpret_cast<const std::int32_t*>(mx + std::size_t{n} * hidden);
  const auto* mw = reinterpret_cast<const float*>(mids + std::size_t{n} * used);
  for (std::uint32_t i = t0; i < n * hidden; i += stride)
    x[i] = ok ? mx[i] : 0.0F;
  for (std::uint32_t i = t0; i < n * used; i += stride) {
    std::int32_t local = -1;
    if (ok) {
      const std::int32_t e = mids[i];
      if (e >= 0 && static_cast<std::uint32_t>(e) < experts)
        local = map[e];
    }
    ids_hot[i] = local;
    weights[i] = ok ? mw[i] : 0.0F;
  }
}

__global__ void FinishKernel(const float* expert_out, const float* weights,
                             const std::int32_t* ids_hot, float* partial,
                             std::uint32_t* answers, std::uint32_t* arrived,
                             std::uint32_t n, std::uint32_t hidden,
                             std::uint32_t used) {
  const std::uint32_t total = n * hidden;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    const std::uint32_t t = i / hidden;
    const std::uint32_t c = i % hidden;
    float acc = 0.0F;
    for (std::uint32_t s = 0; s < used; ++s)
      if (ids_hot[t * used + s] >= 0)
        acc += weights[t * used + s] *
               expert_out[(std::size_t{t} * used + s) * hidden + c];
    partial[i] = acc;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint32_t before = atomicAdd(arrived, 1U);
    if (before == gridDim.x - 1) {
      *arrived = 0;
      __threadfence();
      AddRelease(answers);
    }
  }
}

}  // namespace

void PostKernelLaunch(const float* x, const std::int32_t* ids,
                      const float* weights, const std::int32_t* map,
                      std::int32_t* ids_cold, float* mailbox,
                      std::uint32_t* requests, std::uint32_t* picks,
                      std::uint32_t* arrived, std::uint32_t n,
                      std::uint32_t hidden, std::uint32_t used,
                      hipStream_t stream) {
  hipLaunchKernelGGL(PostKernel, dim3(kExchangeBlocks), dim3(kThreads), 0,
                     stream, x, ids, weights, map, ids_cold, mailbox, requests,
                     picks, arrived, n, hidden, used);
}

void WaitAddKernelLaunch(float* out, const float* partial,
                         const std::uint32_t* requests,
                         const std::uint32_t* answers, std::uint32_t* fault,
                         unsigned long long* waited, std::uint32_t layer,
                         std::uint32_t n, std::uint32_t hidden,
                         std::uint64_t timeout_ticks, hipStream_t stream) {
  hipLaunchKernelGGL(WaitAddKernel, dim3(kExchangeBlocks), dim3(kThreads), 0,
                     stream, out, partial, requests, answers, fault, waited,
                     layer, n, hidden, timeout_ticks);
}

void BeginKernelLaunch(const float* mailbox, const std::uint32_t* requests,
                       const std::uint32_t* answers, std::uint32_t* fault,
                       const std::int32_t* map, float* x, std::int32_t* ids_hot,
                       float* weights, std::uint32_t layer, std::uint32_t n,
                       std::uint32_t hidden, std::uint32_t used,
                       std::uint32_t experts, std::uint64_t timeout_ticks,
                       hipStream_t stream) {
  hipLaunchKernelGGL(BeginKernel, dim3(kExchangeBlocks), dim3(kThreads), 0,
                     stream, mailbox, requests, answers, fault, map, x, ids_hot,
                     weights, layer, n, hidden, used, experts, timeout_ticks);
}

void FinishKernelLaunch(const float* expert_out, const float* weights,
                        const std::int32_t* ids_hot, float* partial,
                        std::uint32_t* answers, std::uint32_t* arrived,
                        std::uint32_t n, std::uint32_t hidden,
                        std::uint32_t used, hipStream_t stream) {
  hipLaunchKernelGGL(FinishKernel, dim3(kExchangeBlocks), dim3(kThreads), 0,
                     stream, expert_out, weights, ids_hot, partial, answers,
                     arrived, n, hidden, used);
}

}  // namespace gufo::models::qwen38_flash_next::rocm::expert_helper
