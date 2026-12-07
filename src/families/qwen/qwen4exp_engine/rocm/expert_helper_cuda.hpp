#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_CUDA_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_CUDA_HPP_

#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_plan.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Expert split with an NVIDIA card as the helper device (GUFO_EXPERT_CUDA=1;
/// docs/internal/cuda-backend-plan.md, docs/internal/expert-mailbox-protocol.md).
///
/// Loads the CUDA plugin (libgufo_cuda.so next to the executable, or the
/// trusted GUFO_CUDA_PLUGIN override), selects the card from GUFO_CUDA_DEVICE
/// (PCI address or UUID; default: the first device), plans each layer's hot
/// experts from the card's free memory (`options.reserve_bytes` kept free,
/// `options.hot_per_layer` / `options.hot_file` as for the HIP helper), builds
/// the shared mailbox and the main-device exchange on the current HIP device
/// and returns the helper that serves both roles. The model's mapped host
/// tensors (`weights`) must outlive the helper; the plugin reads the hot
/// experts from them. Rebalance is not supported.
///
/// With a `plan` from PlanCudaExpertHelper the hot sets are the plan's (the
/// main device may have left them out of its upload); `drops` is what the main
/// device left out when this helper renumbers for a chain.
///
/// Returns nullptr and fills `error_msg` on failure, including a build without
/// CUDA support (GUFO_ENABLE_CUDA=OFF). `device_name` (optional) receives the
/// NVIDIA device's name on success.
std::unique_ptr<IExpertHelper> CreateCudaExpertHelper(
    const ModelWeights& weights, const ExpertHelper::Options& options,
    std::string* error_msg, std::string* device_name = nullptr,
    const ExpertPlan* plan = nullptr, const ExpertPlan* drops = nullptr);

/// The CUDA card's hot sets, decided before the main device uploads anything.
bool PlanCudaExpertHelper(const ModelWeights& weights,
                          const ExpertHelper::Options& options, bool free_main,
                          ExpertPlan* plan, std::string* error_msg);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_CUDA_HPP_
