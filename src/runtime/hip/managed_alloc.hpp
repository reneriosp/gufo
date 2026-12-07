#ifndef GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
#define GUFO_CORE_HIP_MANAGED_ALLOC_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <cstdio>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/hip/state_memory.hpp"
#include "src/runtime/hip/working_set.hpp"

namespace gufo::hip {

/// Managed memory is fine-grain by default, so the GPU keeps it coherent
/// with the CPU during a kernel. Weights and state are filled with hipMemcpy
/// or by kernels, so coarse-grain is enough and lets the GPU cache the pages
/// the way hipMalloc memory is cached.
[[nodiscard]] inline hipError_t AllocateManaged(void** pointer,
                                                std::size_t bytes) {
  const hipError_t status =
      hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  if (status != hipSuccess || pointer == nullptr || *pointer == nullptr ||
      bytes == 0) {
    return status;
  }
  if (hipMemAdvise(*pointer, bytes, hipMemAdviseSetCoarseGrain, 0) !=
      hipSuccess) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
  }
  return hipSuccess;
}

[[nodiscard]] inline hipError_t AllocateDeviceOrManaged(void** pointer,
                                                        std::size_t bytes) {
  hipError_t status = hipMalloc(pointer, bytes);
  if (status == hipErrorOutOfMemory) {
    // Clear the error as it remains sticky
    (void)hipGetLastError();
    status = AllocateManaged(pointer, bytes);
  }
  return status;
}

[[nodiscard]] inline bool CurrentDeviceIsDiscrete() {
  int device = 0;
  int integrated = 1;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                            device) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return integrated == 0;
}

/// Session state and scratch. On the gfx1151 APU the device heap is a cap
/// below physical unified memory (ttm.pages_limit, half of RAM by default)
/// while managed allocations draw on the whole system pool. Both are the
/// same DRAM, so kernels see identical memory either way.
///
/// A discrete card is different: its managed memory is host RAM behind PCIe,
/// so a kernel that reads session state or rollback rows there runs several
/// times slower (on the R9700 the recurrent-state kernel ran 10x slower and
/// the card drew half its power once the weights left less than
/// kDispatchReserve free, which halved decode speed). Session state goes to
/// the card whenever it fits above a 1 GiB reserve, and to managed memory
/// otherwise.
[[nodiscard]] inline hipError_t AllocateDevice(void** pointer,
                                               std::size_t bytes) {
  std::size_t free_bytes = 0;
  if (CurrentDeviceIsDiscrete()) {
    std::size_t total = 0;
    if (PlannedWorkingSet() != 0) {
      // The engine computed what it needs from the card (working_set.hpp) and the weights left exactly that much: the
      // allocations of the working set take it, without a reserve of their own. A request the card cannot hold goes to
      // host memory as before and is counted, so a gap in the plan shows up.
      if (mem::MemGetInfo(&free_bytes, &total) == hipSuccess && bytes > free_bytes) {
        NoteDiscreteFallback(bytes);
        return AllocateManaged(pointer, bytes);
      }
      return AllocateDeviceOrManaged(pointer, bytes);
    }
    // Keep 1 GiB of the card's memory free for command submission.
    constexpr std::uint64_t kDiscreteReserve = 1ull << 30;
    if (mem::MemGetInfo(&free_bytes, &total) == hipSuccess &&
        !(bytes <= free_bytes && free_bytes - bytes >= kDiscreteReserve))
      return AllocateManaged(pointer, bytes);
    return AllocateDeviceOrManaged(pointer, bytes);
  }
  std::size_t total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess ||
      !HeapFitsAboveReserve(free_bytes, bytes)) {
    return AllocateManaged(pointer, bytes);
  }
  return AllocateDeviceOrManaged(pointer, bytes);
}

/// Typed-pointer overloads; hipMalloc itself accepts T**, so match it.
template<typename T>
[[nodiscard]] inline hipError_t AllocateDevice(T** pointer, std::size_t bytes) {
  return AllocateDevice(reinterpret_cast<void**>(pointer), bytes);
}

/// Allocates the weights of one model load with a placement decided once,
/// from the bytes about to be uploaded and the heap free at construction.
class WeightAllocator {
public:
  explicit WeightAllocator(std::uint64_t total_weight_bytes)
      : placement_(Decide(total_weight_bytes)) {}

  [[nodiscard]] Placement placement() const noexcept { return placement_; }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t bytes) const {
    if (placement_ == Placement::kMalloc)
      return AllocateDeviceOrManaged(pointer, bytes);
    return AllocateManaged(pointer, bytes);
  }

  template<typename T>
  [[nodiscard]] hipError_t Allocate(T** pointer, std::size_t bytes) const {
    return Allocate(reinterpret_cast<void**>(pointer), bytes);
  }

private:
  static Placement Decide(std::uint64_t total_weight_bytes) {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return Placement::kManaged;
    // A discrete card whose engine registered its working set keeps exactly that much free; everything else keeps the
    // flat reserve.
    if (const std::uint64_t planned = PlannedWorkingSet(); planned != 0 && CurrentDeviceIsDiscrete()) {
      const PlannedPlacement chosen =
          ChoosePlannedWeightPlacement(free_bytes, total_weight_bytes, planned, PlannedWithoutKv());
      if (chosen.placement == Placement::kMalloc && chosen.reserve != planned)
        std::fprintf(stderr,
                     "[mem-plan] the %.1f MiB working set does not fit beside %.1f MiB of weights: keeping %.1f MiB "
                     "(everything but K/V) free; K/V takes the rest of the card, then host memory\n",
                     static_cast<double>(planned) / (1 << 20), static_cast<double>(total_weight_bytes) / (1 << 20),
                     static_cast<double>(chosen.reserve) / (1 << 20));
      return chosen.placement;
    }
    return ChooseWeightPlacement(free_bytes, total_weight_bytes);
  }

  Placement placement_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
