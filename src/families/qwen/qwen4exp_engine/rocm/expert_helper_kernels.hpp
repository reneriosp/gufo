#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::qwen4exp::rocm::expert_helper {

/// Main device: copies the rows and routing to the mailbox (x, then ids, then
/// weights), masks the helper's experts (`map[e] >= 0`) in `ids_cold` and
/// raises `*requests`.
void PostKernelLaunch(const float* x, const std::int32_t* ids,
                      const float* weights, const std::int32_t* map,
                      const std::int32_t* cold, std::int32_t* ids_cold,
                      float* mailbox, std::uint32_t* requests,
                      std::uint32_t* picks, std::uint32_t* arrived,
                      std::uint32_t n, std::uint32_t hidden, std::uint32_t used,
                      hipStream_t stream);

/// Main device: waits until `*answers` reaches the request count, then adds
/// the helper's partial sums into `out`. A timeout raises `*fault`.
void WaitAddKernelLaunch(float* out, const float* partial,
                         const std::uint32_t* requests,
                         const std::uint32_t* answers, std::uint32_t* fault,
                         unsigned long long* waited, std::uint32_t layer,
                         std::uint32_t n, std::uint32_t hidden,
                         std::uint64_t timeout_ticks, hipStream_t stream);

/// Launches a kernel that does nothing, so the device's code objects are loaded now: a card's free memory read afterwards
/// already excludes what the runtime holds for them (a planner then needs no guess for it).
void TouchModule(hipStream_t stream);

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

// ---- Wide (prefill) passes: whole prompt chunks, F16 rows ----

/// Main device: copies the F16 rows and routing to the wide mailbox, counts
/// the helper's picks per local expert into `hot_counts` (pinned, zeroed by
/// the host), masks the helper's experts in `ids` and zeroes their `weights`
/// (in place), and raises `*requests` from the last block.
void PostWideLaunch(const __half* x_half, std::int32_t* ids, float* weights,
                    const std::int32_t* map, const std::int32_t* cold,
                    std::uint32_t* hot_counts, void* mailbox,
                    std::uint32_t* requests, std::uint32_t* picks,
                    std::uint32_t* arrived, std::uint32_t n,
                    std::uint32_t hidden, std::uint32_t used,
                    hipStream_t stream);

/// One thread waits for a request (`helper` = true: a request beyond the
/// answers) or for the answer to the latest one (false); a timeout raises
/// `*fault`.
void WaitOnlyLaunch(const std::uint32_t* requests, const std::uint32_t* answers,
                    std::uint32_t* fault, unsigned long long* waited,
                    std::uint32_t layer, bool helper,
                    std::uint64_t timeout_ticks, hipStream_t stream);

/// Helper, after WaitOnly: loads the wide mailbox (ids mapped to local
/// experts, weights zeroed for slots it does not hold).
void LoadWideLaunch(const void* mailbox, const std::int32_t* map,
                    const std::uint32_t* fault, __half* x_half,
                    std::int32_t* ids_hot, float* weights, std::uint32_t n,
                    std::uint32_t hidden, std::uint32_t used,
                    std::uint32_t experts, hipStream_t stream);

/// Helper: raises `*answers` (after the partial sums reached the host).
void AnswerLaunch(std::uint32_t* answers, hipStream_t stream);

/// Main device, after WaitOnly: out += partial.
void AddPartialLaunch(float* out, const float* partial,
                      const std::uint32_t* fault, std::size_t count,
                      hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm::expert_helper

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_KERNELS_HPP_
