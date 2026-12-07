// Exact device-memory arithmetic shared by the host planner and the CUDA plugin (pure host code, no CUDA headers).
// A discrete NVIDIA card keeps no guessed reserve: every byte a component takes is computed from its geometry here, the
// component allocates ONE region of exactly that size, and the plugin logs planned against measured use at create.
#pragma once

#include <algorithm>
#include <cstdint>

namespace gufo::cuda {

inline constexpr uint64_t kRegionAlign = 256;            // every buffer inside a region starts on this boundary
inline constexpr uint64_t kAllocGranule = uint64_t{2} << 20;  // cudaMalloc rounds a region up to this [measured, see log]
inline constexpr uint64_t kHelperRows = 64;              // IExpertHelperExchange::kMaxRows
inline constexpr uint64_t kHelperMmqPoolBytes = uint64_t{2} << 20;  // the quantized tier's scratch block of the helper stream

constexpr uint64_t AlignUp(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }
constexpr uint64_t RegionBuffer(uint64_t n) { return AlignUp(std::max<uint64_t>(n, 16), kRegionAlign); }

// The helper's fixed buffers (everything but the hot experts), in the order the plugin carves them.
constexpr uint64_t ExpertHelperFixedBytes(uint64_t layers, uint64_t experts, uint64_t used, uint64_t hidden, uint64_t ff) {
  const uint64_t rows_used = kHelperRows * used;
  return RegionBuffer(layers * experts * 4)           // expert -> local index map
         + RegionBuffer(kHelperRows * hidden * 4)     // input rows
         + RegionBuffer(rows_used * 4)                // routing weights
         + RegionBuffer(rows_used * ff * 4)           // gate output
         + RegionBuffer(rows_used * hidden * 4)       // down output
         + RegionBuffer(rows_used * 4)                // hot ids
         + RegionBuffer(64);                          // arrival counter
}

// The wide (prefill) route's buffers for passes of up to `rows` rows over `hot` experts, in the order both helpers
// allocate them (RoutedCompactRows(slots, hot) is bounded by slots + 16 * hot).
constexpr uint64_t ExpertHelperWideBytes(uint64_t rows, uint64_t used, uint64_t hidden, uint64_t ff, uint64_t hot) {
  if (rows == 0) return 0;
  const uint64_t slots = rows * used;
  const uint64_t compact = slots + 16 * hot;
  const uint64_t tiles = slots / 128 + hot + 8;
  return RegionBuffer(rows * hidden * 2)       // input rows, F16
         + 2 * RegionBuffer(slots * 4)         // weights, ids
         + 2 * RegionBuffer(hot * 4)           // counts, cursors
         + RegionBuffer((hot + 1) * 4)         // bounds
         + 2 * RegionBuffer(compact * 4)       // row and slot maps
         + RegionBuffer(4 * tiles * 4)         // ring of 4 tile maps
         + RegionBuffer(slots * ff * 2)        // up rows
         + RegionBuffer(slots * hidden * 2)    // down rows
         + 2 * RegionBuffer(rows * hidden * 4) // partial sums, zeros
         + RegionBuffer(64);                   // zero gate
}

// Device bytes of a helper holding `hot_weight_bytes` (sum of the aligned per-tensor sizes): two regions, each rounded
// up to the allocation granule by the driver.
constexpr uint64_t ExpertHelperTotalBytes(uint64_t fixed, uint64_t hot_weight_bytes) {
  return AlignUp(fixed + hot_weight_bytes, kAllocGranule) + AlignUp(kHelperMmqPoolBytes, kAllocGranule);
}

}  // namespace gufo::cuda
