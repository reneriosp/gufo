#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_LAYOUT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_LAYOUT_HPP_

// Pure byte layout of the expert-split mailbox (docs/internal/expert-mailbox-protocol.md).
// No HIP/CUDA types: includable from any C++ or CUDA translation unit.

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

/// Cache line / alignment unit of every mailbox region.
inline constexpr std::size_t kMailboxLine = 64;
/// Most rows of one decode-sized pass (= IExpertHelperExchange::kMaxRows).
inline constexpr std::uint32_t kMailboxMaxRows = 64;
/// Fault word value after Abandon (not an error).
inline constexpr std::uint32_t kMailboxAbandoned = 0xFFFFFFFFU;

constexpr std::size_t MailboxRoundUp(std::size_t v, std::size_t to) {
  return (v + to - 1) / to * to;
}

/// Decode-sized mailbox: counters, fault/stat words, pick histogram, then per
/// layer one request region and one answer (partial sums) region.
struct ExpertMailboxLayout {
  std::uint32_t layers{0};
  std::uint32_t experts{0};
  std::uint32_t used{0};
  std::uint32_t hidden{0};
  std::uint32_t max_rows{kMailboxMaxRows};
  /// Per layer, 2 lines: [requests u32 @ +0][pad][answers u32 @ +64][pad].
  std::size_t flags_offset{0};
  std::size_t fault_offset{0};   ///< u32 fault word (own line)
  std::size_t picks_offset{0};   ///< u32 [layers][experts], decode pick histogram
  std::size_t waited_offset{0};  ///< u64 ticks the main device waited (decode)
  std::size_t wide_waited_offset{0};  ///< u64 same for wide passes
  std::size_t mailbox_offset{0};      ///< first per-layer request region
  std::size_t mailbox_stride{0};      ///< bytes per layer's request region
  std::size_t out_offset{0};          ///< first per-layer partial-sum region
  std::size_t out_stride{0};          ///< bytes per layer's partial-sum region
  std::size_t total_bytes{0};

  static constexpr ExpertMailboxLayout Compute(
      std::uint32_t layers, std::uint32_t experts, std::uint32_t used,
      std::uint32_t hidden, std::uint32_t max_rows = kMailboxMaxRows) {
    ExpertMailboxLayout l;
    l.layers = layers;
    l.experts = experts;
    l.used = used;
    l.hidden = hidden;
    l.max_rows = max_rows;
    const std::size_t in_bytes = MailboxRoundUp(
        std::size_t{max_rows} * (hidden + 2 * std::size_t{used}) * 4,
        kMailboxLine);
    l.out_stride = MailboxRoundUp(std::size_t{max_rows} * hidden * 4, kMailboxLine);
    l.flags_offset = 0;
    l.fault_offset = MailboxRoundUp(std::size_t{layers} * 2 * kMailboxLine,
                                    kMailboxLine);
    l.picks_offset = l.fault_offset + kMailboxLine;
    l.waited_offset =
        l.picks_offset +
        MailboxRoundUp(std::size_t{layers} * experts * sizeof(std::uint32_t),
                       kMailboxLine);
    l.wide_waited_offset = l.waited_offset + kMailboxLine;
    l.mailbox_offset = l.wide_waited_offset + kMailboxLine;
    l.mailbox_stride = in_bytes;
    l.out_offset = l.mailbox_offset + std::size_t{layers} * in_bytes;
    l.total_bytes = l.out_offset + std::size_t{layers} * l.out_stride;
    return l;
  }

  [[nodiscard]] constexpr std::size_t RequestsOffset(std::uint32_t layer) const {
    return flags_offset + std::size_t{layer} * 2 * kMailboxLine;
  }
  [[nodiscard]] constexpr std::size_t AnswersOffset(std::uint32_t layer) const {
    return RequestsOffset(layer) + kMailboxLine;
  }
  [[nodiscard]] constexpr std::size_t RowsOffset(std::uint32_t layer) const {
    return mailbox_offset + std::size_t{layer} * mailbox_stride;
  }
  [[nodiscard]] constexpr std::size_t PartialOffset(std::uint32_t layer) const {
    return out_offset + std::size_t{layer} * out_stride;
  }
  [[nodiscard]] constexpr std::size_t PicksOffset(std::uint32_t layer) const {
    return picks_offset + std::size_t{layer} * experts * sizeof(std::uint32_t);
  }
};

/// Wide (prefill) mailbox, a separate allocation: F16 rows + routing in,
/// F32 partial sums out, per-local-expert pick counts, helper-private tile ring.
struct ExpertWideLayout {
  std::uint32_t rows{0};
  std::uint32_t used{0};
  std::uint32_t hidden{0};
  std::uint32_t hot{0};
  std::size_t in_bytes{0};     ///< [x f16 rows*hidden][ids i32 rows*used][w f32 rows*used]
  std::size_t out_offset{0};   ///< == in_bytes
  std::size_t out_bytes{0};    ///< rows*hidden*4 (not rounded)
  std::size_t counts_offset{0};  ///< u32 [hot], zeroed by the main side per layer
  std::size_t tiles_offset{0};   ///< helper-private ring of 4 tile maps (not protocol)
  std::size_t tile_cap{0};       ///< i32 entries per ring slot
  std::size_t total_bytes{0};

  static constexpr ExpertWideLayout Compute(std::uint32_t rows,
                                            std::uint32_t used,
                                            std::uint32_t hidden,
                                            std::uint32_t hot) {
    ExpertWideLayout l;
    l.rows = rows;
    l.used = used;
    l.hidden = hidden;
    l.hot = hot;
    const std::size_t slots = std::size_t{rows} * used;
    l.in_bytes = MailboxRoundUp(std::size_t{rows} * hidden * 2 + slots * 8,
                                kMailboxLine);
    l.out_offset = l.in_bytes;
    l.out_bytes = std::size_t{rows} * hidden * 4;
    l.counts_offset = l.in_bytes + l.out_bytes;
    l.tile_cap = slots / 128 + hot + 8;
    l.tiles_offset =
        l.counts_offset + MailboxRoundUp(hot * sizeof(std::uint32_t), kMailboxLine);
    l.total_bytes = l.tiles_offset + 4 * l.tile_cap * sizeof(std::int32_t);
    return l;
  }
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_LAYOUT_HPP_
