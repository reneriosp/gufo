#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen38_flash_next::rocm::expert_helper {

/// Main device: copies the rows and routing to the mailbox (x, then ids, then
/// weights), masks the helper's experts (`map[e] >= 0`) in `ids_cold` and
/// raises `*requests`.
void PostKernelLaunch(const float* x, const std::int32_t* ids,
                      const float* weights, const std::int32_t* map,
                      std::int32_t* ids_cold, float* mailbox,
                      std::uint32_t* requests, std::uint32_t* picks,
                      std::uint32_t* arrived, std::uint32_t n,
                      std::uint32_t hidden, std::uint32_t used,
                      hipStream_t stream);

/// Main device: waits until `*answers` reaches the request count, then adds
/// the helper's partial sums into `out`. A timeout raises `*fault`.
void WaitAddKernelLaunch(float* out, const float* partial,
                         const std::uint32_t* requests,
                         const std::uint32_t* answers, std::uint32_t* fault,
                         unsigned long long* waited, std::uint32_t layer,
                         std::uint32_t n, std::uint32_t hidden,
                         std::uint64_t timeout_ticks, hipStream_t stream);

/// Helper: waits for a request, then loads the rows, the routing (ids mapped
/// to local expert indices, -1 for experts it does not hold) and the weights.
void BeginKernelLaunch(const float* mailbox, const std::uint32_t* requests,
                       const std::uint32_t* answers, std::uint32_t* fault,
                       const std::int32_t* map, float* x, std::int32_t* ids_hot,
                       float* weights, std::uint32_t layer, std::uint32_t n,
                       std::uint32_t hidden, std::uint32_t used,
                       std::uint32_t experts, std::uint64_t timeout_ticks,
                       hipStream_t stream);

/// Helper: partial[t] = sum over hot slots of weight * expert row, written to
/// the pinned output; the last block raises `*answers`.
void FinishKernelLaunch(const float* expert_out, const float* weights,
                        const std::int32_t* ids_hot, float* partial,
                        std::uint32_t* answers, std::uint32_t* arrived,
                        std::uint32_t n, std::uint32_t hidden,
                        std::uint32_t used, hipStream_t stream);

}  // namespace gufo::models::qwen38_flash_next::rocm::expert_helper

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_
