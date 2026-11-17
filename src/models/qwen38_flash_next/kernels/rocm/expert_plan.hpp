#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_PLAN_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_PLAN_HPP_

#include <cstdint>
#include <vector>

namespace gufo::models::qwen38_flash_next::rocm {

/// Which routed experts each layer's helper device holds (expert split), and
/// which layers' main-device copies are left out of the upload altogether.
/// A layer with `freed` set uploads only its other experts, renumbered in
/// order (`ColdIndex`); the helper then holds the only copy of the hot ones.
struct ExpertPlan {
  std::uint32_t experts{0};  ///< routed experts per layer
  std::uint32_t hot{0};      ///< hot experts per served layer
  /// Per layer: the helper holds hot experts of it.
  std::vector<bool> served;
  /// Per layer: the main device uploads cold experts only.
  std::vector<bool> freed;
  /// Per layer, size `experts`: the expert's index on the helper, or -1.
  std::vector<std::vector<std::int32_t>> local;
  /// Share of the histogram's picks the hot sets cover (0 without one).
  double share{0};

  [[nodiscard]] bool Freed(std::size_t layer) const noexcept {
    return layer < freed.size() && freed[layer];
  }
  [[nodiscard]] bool Hot(std::size_t layer, std::uint32_t expert) const {
    return layer < local.size() && local[layer][expert] >= 0;
  }
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_PLAN_HPP_
