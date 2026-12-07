#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/hip/working_set.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

}  // namespace

int main() {
  using gufo::hip::ChooseWeightPlacement;
  using gufo::hip::HeapFitsAboveReserve;
  using gufo::hip::kDispatchReserve;
  using gufo::hip::Placement;
  constexpr std::uint64_t kGiB = 1ull << 30;

  Expect(kDispatchReserve == 4 * kGiB, "dispatch reserve is 4 GiB");

  Expect(HeapFitsAboveReserve(kDispatchReserve + 100, 100),
         "exactly the reserve remains acceptable");
  Expect(!HeapFitsAboveReserve(kDispatchReserve + 100, 101),
         "one byte under the reserve is rejected");
  Expect(!HeapFitsAboveReserve(kDispatchReserve - 1, 0),
         "free memory already under the reserve is rejected");
  Expect(!HeapFitsAboveReserve(10, 11), "a request above free is rejected");

  // Measured heaps on a 128 GiB Strix Halo: the stock ttm.pages_limit of
  // half RAM, and ttm.pages_limit=32505856 (124 GiB).
  constexpr std::uint64_t kStockHeap = 67147403264ull;
  constexpr std::uint64_t kPagesLimitHeap = 133143986176ull;
  constexpr std::uint64_t kModel = 104 * kGiB;
  constexpr std::uint64_t kSmallModel = 30 * kGiB;

  Expect(ChooseWeightPlacement(kStockHeap, kModel) == Placement::kManaged,
         "a model larger than the stock heap is managed");
  Expect(ChooseWeightPlacement(kPagesLimitHeap, kModel) == Placement::kMalloc,
         "a model that fits the enlarged heap uses hipMalloc");
  Expect(ChooseWeightPlacement(kStockHeap, kSmallModel) == Placement::kMalloc,
         "a model that fits the stock heap uses hipMalloc");
  Expect(ChooseWeightPlacement(kModel + kDispatchReserve, kModel) ==
             Placement::kMalloc,
         "a model leaving exactly the reserve uses hipMalloc");
  Expect(ChooseWeightPlacement(kModel + kDispatchReserve - 1, kModel) ==
             Placement::kManaged,
         "a model eating into the reserve is managed");
  Expect(ChooseWeightPlacement(0, 0) == Placement::kManaged,
         "an empty heap is managed");

  // A 96 GiB BIOS carve-out. Flash-Next Q4 + MTP uploads about 80 GiB of
  // tensors; its shard files total about 106 GiB because the n-gram table
  // stays on disk. Sizing from the files would wrongly go managed.
  constexpr std::uint64_t kCarveOut = 96 * kGiB;
  constexpr std::uint64_t kUploaded = 85464330752ull;
  constexpr std::uint64_t kShardFiles = 114121223040ull;
  Expect(ChooseWeightPlacement(kCarveOut, kUploaded) == Placement::kMalloc,
         "the uploaded tensors fit a 96 GiB carve-out above the reserve");
  Expect(ChooseWeightPlacement(kCarveOut, kShardFiles) == Placement::kManaged,
         "the shard-file total would not fit that carve-out");

  // A discrete card keeps its engine's computed working set instead of the flat reserve.
  {
    using gufo::hip::DiscreteWorkingSetBytes;
    using gufo::hip::WorkingSetTerms;
    WorkingSetTerms t;
    t.sessions = 2;
    t.session_fixed_bytes = 100;
    t.session_kv_bytes = 700;
    t.rollback_bytes = 50;
    t.scratch_bytes = 1000;
    t.vision_bytes = 30;
    t.pool_bytes = 20;
    t.other_bytes = 5;
    Expect(DiscreteWorkingSetBytes(t) == 2 * 850 + 1000 + 30 + 20 + 5, "working set: per-session terms scale with sessions");
    t.sessions = 0;
    Expect(DiscreteWorkingSetBytes(t) == 850 + 1055, "working set: at least one session");
    Expect(gufo::hip::RoundGranule(1) == (2u << 20) && gufo::hip::RoundGranule(2u << 20) == (2u << 20) &&
               gufo::hip::RoundGranule((2u << 20) + 1) == (4u << 20),
           "working set: 2 MiB granule");
    const std::uint64_t weights = 26 * kGiB;
    const std::uint64_t plan = 4 * kGiB + 400 * (1 << 20);
    Expect(ChooseWeightPlacement(weights + plan, weights, plan) == Placement::kMalloc, "weights fit above the computed set");
    Expect(ChooseWeightPlacement(weights + plan - 1, weights, plan) == Placement::kManaged, "a byte short of the set goes managed");
    Expect(HeapFitsAboveReserve(100, 100, 0), "no reserve: everything fits");
    Expect(gufo::hip::PlannedWorkingSet() == 0, "nothing is registered by default (flat reserve everywhere else)");
    gufo::hip::SetPlannedWorkingSet(plan);
    Expect(gufo::hip::PlannedWorkingSet() == plan, "registered working set reads back");
    gufo::hip::SetPlannedWorkingSet(0);
    gufo::hip::NoteDiscreteFallback(4096);
    Expect(gufo::hip::DiscreteFallbackBytes() == 4096, "fallbacks are counted");
  }

  // R9700, Qwen4: 500k context makes the computed set too large to sit beside
  // the weights; they must not move to host memory for that.
  {
    using gufo::hip::ChoosePlannedWeightPlacement;
    constexpr std::uint64_t kFree = 31 * kGiB;
    constexpr std::uint64_t kWeights = 26 * kGiB;
    const auto small = ChoosePlannedWeightPlacement(kFree, kWeights, 4 * kGiB, 3 * kGiB);
    Expect(small.placement == Placement::kMalloc && small.reserve == 4 * kGiB, "a set that fits is kept");
    const auto large = ChoosePlannedWeightPlacement(kFree, kWeights, 14 * kGiB, 4 * kGiB);
    Expect(large.placement == Placement::kMalloc && large.reserve == 4 * kGiB, "only the part without K/V is kept free");
    const auto none = ChoosePlannedWeightPlacement(kFree, 30 * kGiB, 14 * kGiB, 4 * kGiB);
    Expect(none.placement == Placement::kManaged, "weights that do not fit at all are managed");
    gufo::hip::WorkingSetTerms t;
    t.sessions = 2;
    t.session_kv_bytes = 700;
    t.scratch_bytes = 10;
    t.rollback_bytes = 5;
    Expect(gufo::hip::WorkingSetWithoutKvBytes(t) == 20, "the set without K/V");
  }

  // What K/V must leave free: the set without K/V, less what has been taken for it already.
  {
    using gufo::hip::PendingNonKvBytes;
    Expect(PendingNonKvBytes(4060, 6300, 4128, 0) == 4060 - 2172, "what is still to come stays free");
    Expect(PendingNonKvBytes(4060, 6300, 3152, 976) == 4060 - 2172, "K/V on the card is not taken for the rest");
    Expect(PendingNonKvBytes(4060, 9000, 100, 0) == 0, "nothing pending once the set is taken");
  }

  std::cout << "Weight placement checks passed.\n";
}
