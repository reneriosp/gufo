#ifndef GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
#define GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_

#include <cstdint>

namespace gufo::hip {

/// Keep this much free in the device heap for driver command submission.
inline constexpr std::uint64_t kDispatchReserve = 4ull << 30;

/// True when `bytes` can be taken from `free_bytes` and still leave
/// kDispatchReserve.
[[nodiscard]] inline bool HeapFitsAboveReserve(std::uint64_t free_bytes,
                                               std::uint64_t bytes) {
  return bytes <= free_bytes && free_bytes - bytes >= kDispatchReserve;
}

/// Same, with the caller's own reserve (a discrete card: the engine's computed working set, working_set.hpp).
[[nodiscard]] inline bool HeapFitsAboveReserve(std::uint64_t free_bytes,
                                               std::uint64_t bytes,
                                               std::uint64_t reserve) {
  return bytes <= free_bytes && free_bytes - bytes >= reserve;
}

enum class Placement { kMalloc, kManaged };

[[nodiscard]] inline Placement ChooseWeightPlacement(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes) {
  return HeapFitsAboveReserve(free_bytes, total_weight_bytes)
             ? Placement::kMalloc
             : Placement::kManaged;
}

[[nodiscard]] inline Placement ChooseWeightPlacement(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes,
    std::uint64_t reserve) {
  return HeapFitsAboveReserve(free_bytes, total_weight_bytes, reserve)
             ? Placement::kMalloc
             : Placement::kManaged;
}

/// Weights on a discrete card whose engine computed a working set.
struct PlannedPlacement {
  Placement placement{Placement::kManaged};
  std::uint64_t reserve{0};  ///< what stays free after the weights
};

/// The weights go on the card above the computed working set. When the whole
/// set does not fit beside them (a long context: K/V for all of it is most of
/// the set), only the part without K/V is kept free and K/V takes what is left
/// before it overflows to host memory. Weights in host memory are read over
/// PCIe on every token (Qwen4 at 500k: 3.5 instead of 100 tok/s).
[[nodiscard]] inline PlannedPlacement ChoosePlannedWeightPlacement(
    std::uint64_t free_bytes, std::uint64_t total_weight_bytes,
    std::uint64_t working_set, std::uint64_t without_kv) {
  if (ChooseWeightPlacement(free_bytes, total_weight_bytes, working_set) ==
      Placement::kMalloc)
    return {Placement::kMalloc, working_set};
  return {ChooseWeightPlacement(free_bytes, total_weight_bytes, without_kv),
          without_kv};
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_HEAP_PLACEMENT_HPP_
