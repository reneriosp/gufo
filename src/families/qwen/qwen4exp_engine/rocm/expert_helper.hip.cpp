// Kernels of the expert split (expert_helper.hpp): the request/answer
// handshake through pinned host memory and the row exchange around it.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_kernels.hpp"

namespace gufo::models::qwen4exp::rocm::expert_helper {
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
                           const std::int32_t* cold, std::int32_t* ids_cold,
                           float* mailbox, std::uint32_t* requests,
                           std::uint32_t* picks, std::uint32_t* arrived,
                           std::uint32_t n, std::uint32_t hidden,
                           std::uint32_t used) {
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
    ids_cold[i] = e < 0 ? e : (map[e] >= 0 ? -1 : cold[e]);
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

__global__ void PostWideKernel(const __half* x_half, std::int32_t* ids,
                               float* weights, const std::int32_t* map,
                               const std::int32_t* cold,
                               std::uint32_t* hot_counts, void* mailbox,
                               std::uint32_t* requests, std::uint32_t* picks,
                               std::uint32_t* arrived, std::uint32_t n,
                               std::uint32_t hidden, std::uint32_t used) {
  auto* mx = static_cast<uint4*>(mailbox);
  const std::size_t x_bytes = std::size_t{n} * hidden * sizeof(__half);
  auto* mids =
      reinterpret_cast<std::int32_t*>(static_cast<char*>(mailbox) + x_bytes);
  auto* mw = reinterpret_cast<float*>(mids + std::size_t{n} * used);
  const std::size_t t0 = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
  const auto* src = reinterpret_cast<const uint4*>(x_half);
  for (std::size_t i = t0; i < x_bytes / sizeof(uint4); i += stride)
    mx[i] = src[i];
  for (std::size_t i = t0; i < std::size_t{n} * used; i += stride) {
    const std::int32_t e = ids[i];
    mids[i] = e;
    mw[i] = weights[i];
    if (e >= 0) {
      atomicAdd(picks + e, 1U);
      const std::int32_t local = map[e];
      if (local >= 0) {
        atomicAdd(hot_counts + local, 1U);
        ids[i] = -1;
        weights[i] = 0.0F;
      } else {
        ids[i] = cold[e];  // this device's own numbering of the expert
      }
    }
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint32_t before = atomicAdd(arrived, 1U);
    if (before == gridDim.x - 1) {
      *arrived = 0;
      __threadfence();
      AddRelease(requests);
    }
  }
}

__global__ void WaitOnlyKernel(const std::uint32_t* requests,
                               const std::uint32_t* answers,
                               std::uint32_t* fault, unsigned long long* waited,
                               std::uint32_t layer, bool helper,
                               std::uint64_t timeout_ticks) {
  const std::uint64_t begun = wall_clock64();
  bool ok;
  if (helper) {
    const std::uint32_t target = LoadAcquire(answers) + 1;
    ok = Spin(
        [&] {
          return static_cast<std::int32_t>(LoadAcquire(requests) - target) >= 0;
        },
        fault, timeout_ticks);
  } else {
    const std::uint32_t target = LoadAcquire(requests);
    ok = Spin(
        [&] {
          return static_cast<std::int32_t>(LoadAcquire(answers) - target) >= 0;
        },
        fault, timeout_ticks);
  }
  if (!ok)
    RaiseFault(fault, layer);
  if (!helper && waited != nullptr)
    atomicAdd(waited, static_cast<unsigned long long>(wall_clock64() - begun));
}

__global__ void LoadWideKernel(const void* mailbox, const std::int32_t* map,
                               const std::uint32_t* fault, __half* x_half,
                               std::int32_t* ids_hot, float* weights,
                               std::uint32_t n, std::uint32_t hidden,
                               std::uint32_t used, std::uint32_t experts) {
  const bool ok = __hip_atomic_load(fault, __ATOMIC_RELAXED,
                                    __HIP_MEMORY_SCOPE_SYSTEM) == 0;
  const std::size_t x_bytes = std::size_t{n} * hidden * sizeof(__half);
  const auto* mx = static_cast<const uint4*>(mailbox);
  const auto* mids = reinterpret_cast<const std::int32_t*>(
      static_cast<const char*>(mailbox) + x_bytes);
  const auto* mw = reinterpret_cast<const float*>(mids + std::size_t{n} * used);
  const std::size_t t0 = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
  auto* dst = reinterpret_cast<uint4*>(x_half);
  for (std::size_t i = t0; i < x_bytes / sizeof(uint4); i += stride)
    dst[i] = ok ? mx[i] : uint4{0, 0, 0, 0};
  for (std::size_t i = t0; i < std::size_t{n} * used; i += stride) {
    std::int32_t local = -1;
    if (ok) {
      const std::int32_t e = mids[i];
      if (e >= 0 && static_cast<std::uint32_t>(e) < experts)
        local = map[e];
    }
    ids_hot[i] = local;
    weights[i] = ok && local >= 0 ? mw[i] : 0.0F;
  }
}

__global__ void TouchKernel() {}

__global__ void AnswerKernel(std::uint32_t* answers) {
  __threadfence_system();
  AddRelease(answers);
}

__global__ void AddPartialKernel(float* out, const float* partial,
                                 const std::uint32_t* fault,
                                 std::size_t count) {
  if (__hip_atomic_load(fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) !=
      0)
    return;
  const std::size_t stride = std::size_t{gridDim.x} * blockDim.x;
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += stride)
    out[i] += partial[i];
}

unsigned WideBlocks(std::size_t items) {
  return static_cast<unsigned>(
      std::min<std::size_t>(1024, (items + kThreads * 4 - 1) / (kThreads * 4)));
}

}  // namespace

void PostWideLaunch(const __half* x_half, std::int32_t* ids, float* weights,
                    const std::int32_t* map, const std::int32_t* cold,
                    std::uint32_t* hot_counts, void* mailbox,
                    std::uint32_t* requests, std::uint32_t* picks,
                    std::uint32_t* arrived, std::uint32_t n,
                    std::uint32_t hidden, std::uint32_t used,
                    hipStream_t stream) {
  hipLaunchKernelGGL(
      PostWideKernel, dim3(WideBlocks(std::size_t{n} * hidden / 8)),
      dim3(kThreads), 0, stream, x_half, ids, weights, map, cold, hot_counts,
      mailbox, requests, picks, arrived, n, hidden, used);
}

void WaitOnlyLaunch(const std::uint32_t* requests, const std::uint32_t* answers,
                    std::uint32_t* fault, unsigned long long* waited,
                    std::uint32_t layer, bool helper,
                    std::uint64_t timeout_ticks, hipStream_t stream) {
  hipLaunchKernelGGL(WaitOnlyKernel, dim3(1), dim3(1), 0, stream, requests,
                     answers, fault, waited, layer, helper, timeout_ticks);
}

void LoadWideLaunch(const void* mailbox, const std::int32_t* map,
                    const std::uint32_t* fault, __half* x_half,
                    std::int32_t* ids_hot, float* weights, std::uint32_t n,
                    std::uint32_t hidden, std::uint32_t used,
                    std::uint32_t experts, hipStream_t stream) {
  hipLaunchKernelGGL(LoadWideKernel,
                     dim3(WideBlocks(std::size_t{n} * hidden / 8)),
                     dim3(kThreads), 0, stream, mailbox, map, fault, x_half,
                     ids_hot, weights, n, hidden, used, experts);
}

void TouchModule(hipStream_t stream) {
  hipLaunchKernelGGL(TouchKernel, dim3(1), dim3(1), 0, stream);
}

void AnswerLaunch(std::uint32_t* answers, hipStream_t stream) {
  hipLaunchKernelGGL(AnswerKernel, dim3(1), dim3(1), 0, stream, answers);
}

void AddPartialLaunch(float* out, const float* partial,
                      const std::uint32_t* fault, std::size_t count,
                      hipStream_t stream) {
  hipLaunchKernelGGL(AddPartialKernel, dim3(WideBlocks(count)), dim3(kThreads),
                     0, stream, out, partial, fault, count);
}

void PostKernelLaunch(const float* x, const std::int32_t* ids,
                      const float* weights, const std::int32_t* map,
                      const std::int32_t* cold, std::int32_t* ids_cold,
                      float* mailbox, std::uint32_t* requests,
                      std::uint32_t* picks, std::uint32_t* arrived,
                      std::uint32_t n, std::uint32_t hidden, std::uint32_t used,
                      hipStream_t stream) {
  hipLaunchKernelGGL(PostKernel, dim3(kExchangeBlocks), dim3(kThreads), 0,
                     stream, x, ids, weights, map, cold, ids_cold, mailbox,
                     requests, picks, arrived, n, hidden, used);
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

}  // namespace gufo::models::qwen4exp::rocm::expert_helper
