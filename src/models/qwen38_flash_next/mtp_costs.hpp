#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen38_flash_next {

/// Which model the cost tables describe: the draft-length policy prices a
/// cycle of N rows from them.
enum class MtpCostProfile : std::uint8_t { kFlashNext, kQwen4 };

// gfx1151, pinned Flash-Next Q4 target/Q8 MTP, 2026-09-20. Milliseconds per
// cohort, including catch-up, recursive proposals and target verification.
// Rows are widths 1..8 (width 1 is headless MTP catch-up plus ordinary decode).
// Reproduce with qwen38_flash_next_gpu_probe --cost-audit 0. Allocation and C1
// graph capture are warmed outside the measurement; each row is the median
// of three complete cycles. Use --depth N to audit one depth. See benchmarks.
// C1/d0 was remeasured with invariant MTP cache projections for issue #300.
inline constexpr float kMtpCycleMilliseconds[3][5][8] = {
    {
        // Context 0
        {38.5F, 47.3F, 56.1F, 65.7F, 74.1F, 82.2F, 89.7F, 96.8F},         // C1
        {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F, 145.8F},     // C2
        {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F, 234.3F},   // C4
        {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F, 325.8F},  // C6
        {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F, 411.1F},  // C8
    },
    {
        // Context 4096
        {39.7F, 49.3F, 59.8F, 69.7F, 79.1F, 89.1F, 98.6F, 108.8F},        // C1
        {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},     // C2
        {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},   // C4
        {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},  // C6
        {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},  // C8
    },
    {
        // Context 32768
        {42.5F, 51.9F, 61.5F, 71.1F, 82.5F, 92.5F, 103.6F, 112.6F},        // C1
        {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},      // C2
        {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},    // C4
        {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},   // C6
        {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F, 490.9F},  // C8
    },
};

// C1 sampled-prefix head, same weights, 2026-10-23. Fixed token histories at
// depths 0/4096/32768, median of three warmed complete cycles on ROCm 7.2.3;
// matched ROCm 10.1 cycles agree within 2%. Full-head and concurrent costs
// above remain separate: pricing the smaller head as a full projection
// unnecessarily shortens profitable draft chains. See the model's ROCM.md.
// Full target-row transfers also retain the original curve in the engine.
inline constexpr float kMtpSampledSubsetMilliseconds[3][8] = {
    {34.4F, 42.3F, 47.1F, 53.1F, 59.3F, 64.5F, 72.0F, 78.9F},
    {35.1F, 42.9F, 48.7F, 54.8F, 60.8F, 66.5F, 74.3F, 81.5F},
    {35.2F, 42.9F, 48.9F, 55.1F, 60.9F, 66.5F, 74.4F, 81.5F},
};

// Qwen4-35B-A3B on gfx1151 (Unsloth UD-Q4_K_XL target, Q8_0 MTP sidecar),
// 2026-12-04. Same procedure as the Flash-Next tables above:
// qwen38_flash_next_gpu_probe --cost-audit 0 (and --cost-audit 1
// --sampled-head), run three times; each cell is the median of all readings and
// each row is made non-decreasing in width. A single row costs about half of
// Flash-Next's (19 ms against 38.5 ms at C1) while extra rows cost a little
// more relative to it at C1 (width 4: 1.86x against 1.71x), so the policy
// picks somewhat shorter chains. Measured with another session's CPU work on
// the machine; remeasure on a quiet one.
// tools/qwen4/mtp_costs_table.py regenerates the first table from the logs.
inline constexpr float kMtpCycleMillisecondsQwen4[3][5][8] = {
    {
        // Context 0
        {19.0F, 24.8F, 29.8F, 35.2F, 40.0F, 45.0F, 49.1F, 55.3F},       // C1
        {23.4F, 30.7F, 37.5F, 45.2F, 54.5F, 61.2F, 67.8F, 75.8F},       // C2
        {28.2F, 39.4F, 53.0F, 64.1F, 77.4F, 87.3F, 100.6F, 115.3F},     // C4
        {33.1F, 50.6F, 68.3F, 83.1F, 99.2F, 119.1F, 136.0F, 155.5F},    // C6
        {38.1F, 57.9F, 79.1F, 101.8F, 124.3F, 143.9F, 166.6F, 190.6F},  // C8
    },
    {
        // Context 4096
        {20.0F, 25.7F, 30.9F, 35.9F, 41.5F, 46.3F, 51.2F, 57.7F},       // C1
        {24.6F, 32.9F, 40.3F, 47.6F, 57.7F, 64.4F, 72.4F, 81.6F},       // C2
        {30.8F, 42.9F, 57.5F, 68.3F, 82.9F, 93.7F, 108.8F, 124.8F},     // C4
        {36.8F, 56.0F, 74.2F, 89.3F, 106.3F, 127.8F, 146.2F, 168.2F},   // C6
        {44.9F, 67.2F, 90.5F, 115.2F, 141.1F, 163.9F, 186.7F, 207.8F},  // C8
    },
    {
        // Context 32768
        {20.5F, 26.2F, 31.6F, 36.7F, 42.2F, 48.5F, 53.4F, 59.7F},       // C1
        {25.4F, 34.3F, 41.8F, 49.2F, 59.9F, 65.5F, 73.2F, 80.6F},       // C2
        {32.5F, 44.8F, 59.5F, 69.9F, 85.8F, 96.6F, 110.7F, 125.1F},     // C4
        {40.6F, 57.5F, 75.0F, 90.0F, 108.4F, 129.4F, 148.7F, 170.5F},   // C6
        {44.1F, 66.2F, 87.9F, 110.9F, 136.2F, 158.0F, 185.6F, 212.9F},  // C8
    },
};

inline constexpr float kMtpSampledSubsetMillisecondsQwen4[3][8] = {
    {19.3F, 23.4F, 26.5F, 30.0F, 33.0F, 36.1F, 39.2F, 43.1F},
    {20.2F, 23.9F, 27.4F, 31.0F, 35.0F, 38.1F, 41.1F, 45.3F},
    {20.2F, 24.4F, 27.9F, 31.6F, 35.2F, 38.2F, 41.2F, 45.1F},
};

// Seeded sampled policy uses fixed configured capacity for reproducibility;
// greedy batch policy uses these curves to bootstrap each physical occupancy,
// and a greedy or unseeded sampled request uses the row for the requests
// decoding with it (MtpPolicyConcurrency).
// Intermediate capacities use the next measured cohort. Context costs
// interpolate, then extrapolate the measured QSA slope to the native limit.
[[nodiscard]] inline std::array<float, 8> MtpCycleCosts(
    std::uint32_t context, std::uint32_t concurrency,
    bool sampled_subset = false,
    MtpCostProfile profile = MtpCostProfile::kFlashNext) noexcept {
  const bool qwen4 = profile == MtpCostProfile::kQwen4;
  const auto& cycle =
      qwen4 ? kMtpCycleMillisecondsQwen4 : kMtpCycleMilliseconds;
  const auto& subset = qwen4 ? kMtpSampledSubsetMillisecondsQwen4
                             : kMtpSampledSubsetMilliseconds;
  const auto cohort = concurrency <= 1   ? 0
                      : concurrency <= 2 ? 1
                      : concurrency <= 4 ? 2
                      : concurrency <= 6 ? 3
                                         : 4;
  const auto interval = context <= 4096 ? 0 : 1;
  const float fraction =
      interval == 0
          ? static_cast<float>(context) / 4096.0F
          : static_cast<float>(std::min(context, 262144U) - 4096) / 28672.0F;
  const auto* low_row = sampled_subset && cohort == 0 ? subset[interval]
                                                      : cycle[interval][cohort];
  const auto* high_row = sampled_subset && cohort == 0
                             ? subset[interval + 1]
                             : cycle[interval + 1][cohort];
  std::array<float, 8> costs{};
  for (std::size_t i = 0; i < costs.size(); ++i) {
    const auto low = low_row[i];
    const auto high = high_row[i];
    costs[i] = low + fraction * std::max(high - low, 0.0F);
    if (fraction > 1.0F && i != 0) {
      // Independently extrapolated noisy slopes can cross at long contexts.
      // Preserve at least the last measured marginal cost of another draft.
      const auto marginal = high - high_row[i - 1];
      costs[i] = std::max(costs[i], costs[i - 1] + marginal);
    }
  }
  return costs;
}

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
