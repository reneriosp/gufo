#include "check.hpp"
#include "src/runtime/cuda/memory_plan.hpp"

using namespace gufo::cuda;
constexpr uint64_t MiB = 1ull << 20;

int main() {
  CHECK(AlignUp(1, 256) == 256 && AlignUp(256, 256) == 256 && AlignUp(257, 256) == 512);
  CHECK(RegionBuffer(0) == 256 && RegionBuffer(16) == 256 && RegionBuffer(300) == 512);
  // Flash-Next: 48 layers, 512 experts, 8 used, hidden 2560 (the helper's fixed buffers, in the plugin's order)
  const uint64_t fixed = ExpertHelperFixedBytes(48, 512, 8, 2560, 1536);
  const uint64_t rows_used = kHelperRows * 8;
  const uint64_t expect = RegionBuffer(48 * 512 * 4) + RegionBuffer(kHelperRows * 2560 * 4) + RegionBuffer(rows_used * 4) +
                          RegionBuffer(rows_used * 1536 * 4) + RegionBuffer(rows_used * 2560 * 4) + RegionBuffer(rows_used * 4) + RegionBuffer(64);
  CHECK(fixed == expect);
  // two regions rounded to the driver granule, plus the quantized tier's block
  CHECK(ExpertHelperTotalBytes(fixed, 0) % kAllocGranule == 0);
  CHECK(ExpertHelperTotalBytes(fixed, 10 * MiB) >= fixed + 10 * MiB + kHelperMmqPoolBytes);
  CHECK(ExpertHelperTotalBytes(fixed, 10 * MiB) - (fixed + 10 * MiB + kHelperMmqPoolBytes) < 2 * kAllocGranule);
  return 0;
}
