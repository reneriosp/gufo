#ifndef GUFO_CORE_HIP_WORKING_SET_HPP_
#define GUFO_CORE_HIP_WORKING_SET_HPP_

// The working set of an engine on a DISCRETE card, computed instead of guessed (docs: no flat reserve on external GPUs).
// An integrated GPU shares RAM with the PC and keeps kDispatchReserve; a discrete card's memory is the model's alone, so
// what must stay free after the weights is exactly what the engine will allocate next: session state, K/V at the
// configured context, rollback rows, pass scratch, the vision encoder, scratch arenas. One pure function sums the terms;
// the engine fills them from the same formulas its allocation code uses.

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace gufo::hip {

inline constexpr std::uint64_t kDeviceGranule = std::uint64_t{2} << 20;  // allocation / region page

struct WorkingSetTerms {
  std::uint64_t sessions{1};
  std::uint64_t session_fixed_bytes{0};  ///< per session: recurrent state, index rings, pooled keys, control, draft rows
  std::uint64_t session_kv_bytes{0};     ///< per session: K/V at max_context
  std::uint64_t rollback_bytes{0};       ///< per session: rollback rows
  std::uint64_t scratch_bytes{0};        ///< pass scratch of the executor(s), logits included
  std::uint64_t vision_bytes{0};         ///< vision encoder weights uploaded after the text weights
  std::uint64_t pool_bytes{0};           ///< quantized tier scratch blocks, workspaces
  std::uint64_t other_bytes{0};          ///< anything else the engine names and counts
};

[[nodiscard]] constexpr std::uint64_t RoundGranule(std::uint64_t bytes) {
  return (bytes + kDeviceGranule - 1) / kDeviceGranule * kDeviceGranule;
}

/// Bytes the engine will take from the card once the weights are in.
[[nodiscard]] constexpr std::uint64_t DiscreteWorkingSetBytes(const WorkingSetTerms& t) {
  const std::uint64_t per_session = t.session_fixed_bytes + t.session_kv_bytes + t.rollback_bytes;
  return std::max<std::uint64_t>(t.sessions, 1) * per_session + t.scratch_bytes + t.vision_bytes + t.pool_bytes + t.other_bytes;
}

/// The set without the K/V: what must be on the card whatever the context.
[[nodiscard]] constexpr std::uint64_t WorkingSetWithoutKvBytes(WorkingSetTerms t) {
  t.session_kv_bytes = 0;
  return DiscreteWorkingSetBytes(t);
}

/// What is still to be taken from the card for everything that is not K/V, when K/V is about to be placed: the planned
/// set without K/V, less what the card has already given to it (everything taken since the weights, except the K/V there).
[[nodiscard]] constexpr std::uint64_t PendingNonKvBytes(std::uint64_t without_kv, std::uint64_t free_after_weights,
                                                        std::uint64_t free_now, std::uint64_t kv_on_card) {
  const std::uint64_t taken = free_after_weights > free_now ? free_after_weights - free_now : 0;
  const std::uint64_t others = taken > kv_on_card ? taken - kv_on_card : 0;
  return without_kv > others ? without_kv - others : 0;
}

namespace detail {
inline std::atomic<std::uint64_t>& AfterWeightsSlot() {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}
inline std::atomic<std::uint64_t>& KvOnCardSlot() {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}
inline std::atomic<std::uint64_t>& WithoutKvSlot() {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}
inline std::atomic<std::uint64_t>& PlannedSlot() {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}
inline std::atomic<std::uint64_t>& FallbackSlot() {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}
}  // namespace detail

/// The engine registers its computed working set before it uploads weights; 0 clears it. Engines that register nothing keep
/// the flat kDispatchReserve on every card.
inline void SetPlannedWorkingSet(std::uint64_t bytes, std::uint64_t without_kv = 0) {
  detail::PlannedSlot().store(bytes, std::memory_order_relaxed);
  detail::WithoutKvSlot().store(without_kv != 0 ? without_kv : bytes, std::memory_order_relaxed);
}
[[nodiscard]] inline std::uint64_t PlannedWithoutKv() { return detail::WithoutKvSlot().load(std::memory_order_relaxed); }
[[nodiscard]] inline std::uint64_t PlannedWorkingSet() { return detail::PlannedSlot().load(std::memory_order_relaxed); }
/// Card memory free once the weights were in; 0 until the engine has uploaded them.
inline void SetFreeAfterWeights(std::uint64_t bytes) { detail::AfterWeightsSlot().store(bytes, std::memory_order_relaxed); }
[[nodiscard]] inline std::uint64_t FreeAfterWeights() { return detail::AfterWeightsSlot().load(std::memory_order_relaxed); }
inline void AddKvOnCard(std::uint64_t bytes) { detail::KvOnCardSlot().fetch_add(bytes, std::memory_order_relaxed); }
inline void RemoveKvOnCard(std::uint64_t bytes) { detail::KvOnCardSlot().fetch_sub(bytes, std::memory_order_relaxed); }
[[nodiscard]] inline std::uint64_t KvOnCardBytes() { return detail::KvOnCardSlot().load(std::memory_order_relaxed); }
/// Bytes of session state or scratch that a discrete card could not take and that went to host memory instead (a gap in the
/// plan; each costs decode speed). Counted by AllocateDevice.
inline void NoteDiscreteFallback(std::uint64_t bytes) { detail::FallbackSlot().fetch_add(bytes, std::memory_order_relaxed); }
[[nodiscard]] inline std::uint64_t DiscreteFallbackBytes() { return detail::FallbackSlot().load(std::memory_order_relaxed); }

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_WORKING_SET_HPP_
