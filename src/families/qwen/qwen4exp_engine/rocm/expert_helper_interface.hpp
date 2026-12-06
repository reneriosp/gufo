#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_INTERFACE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_INTERFACE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace gufo::models::qwen4exp::rocm {

/// Expert split, helper-device role: the device that holds a copy of each
/// layer's hottest routed experts and computes them for the main device.
/// Everything here is host-side work that touches only the helper device
/// (and the pinned mailbox it maps); it is the part a different vendor's
/// backend (CUDA) re-implements. None of these methods run on the main
/// device's stream and none is called while the main device records a graph.
/// Errors are reported through `error_msg` and a false/negative result; no
/// method throws across this interface.
class IExpertHelperDevice {
public:
  virtual ~IExpertHelperDevice() = default;

  /// Helper device ordinal (in its own runtime's numbering). Informational.
  [[nodiscard]] virtual int device() const noexcept = 0;
  /// Hot experts held per layer.
  [[nodiscard]] virtual std::uint32_t hot_per_layer() const noexcept = 0;
  /// Bytes of expert weights resident on the helper device.
  [[nodiscard]] virtual std::size_t resident_bytes() const noexcept = 0;
  /// Pass executions started on the helper.
  [[nodiscard]] virtual std::uint64_t launches() const noexcept = 0;
  /// Share of the routing histogram's picks the hot sets cover (0 without
  /// one).
  [[nodiscard]] virtual double expected_share() const noexcept = 0;

  /// Sizes the wide route (prefill chunks, F16 rows) for passes of up to
  /// `rows` rows. Called once, before the first pass.
  virtual bool EnableWide(std::uint32_t rows, std::string* error_msg) = 0;

  /// Host, called once per execution of the main device's decode-sized pass,
  /// before that pass is enqueued: runs (the first time eagerly, then a
  /// captured graph) the helper's side of layers [lo, hi) for an `n`-row
  /// pass. The helper's work waits (spins with a timeout) for the main
  /// device's Post of each layer. Returns false on error.
  virtual bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
                      std::string* error_msg) = 0;
  /// Host, wide route: once the main device's PostWide of `layer` has
  /// completed (its counts arrived in the mailbox), queues the helper's side
  /// of that layer (tile map, experts, partial sums, answer).
  virtual bool LaunchWide(std::uint32_t layer, std::uint32_t n,
                          std::string* error_msg) = 0;
  /// Fails when a wait timed out since the last call (the timeout is ~4 s;
  /// the pass then fails fast instead of hanging a GPU) and resynchronizes
  /// the request/answer counters. Call after the main stream has drained.
  virtual bool CheckFault(std::string* error_msg) = 0;
  /// The main device will not post the rest of the pass it launched (a
  /// cancelled batch): ends the helper's waits at once (the fault word reads
  /// kAbandoned, which is not an error) and resynchronizes. Host, no device
  /// work required from the main device.
  virtual void Abandon() = 0;
  /// Drains the helper device's stream.
  virtual bool Synchronize(std::string* error_msg) = 0;
  /// Counts a finished decode pass (statistics and logging only).
  virtual void NotePass() = 0;
  /// Re-ranks each layer's experts by `scores` ([layer][expert]) and swaps up
  /// to `max_layers` layers' best improvements (at most `max_swaps` experts
  /// each) into the helper's memory; returns the experts swapped, -1 on an
  /// error. Both devices must be idle (after a synchronized pass).
  virtual int Rebalance(std::span<const double> scores,
                        std::uint32_t max_layers, std::uint32_t max_swaps,
                        std::string* error_msg) = 0;
};

/// Expert split, main-device role: the exchange the main device performs
/// through the pinned mailbox that both devices map. These methods enqueue
/// kernels on the main device's own stream (so they are recorded into the
/// main device's graph during capture) and take device pointers into the main
/// device's scratch. They are vendor independent: whichever vendor the helper
/// device is, the main (ROCm) device only reads and writes pinned host memory
/// (rows, routing ids, partial sums, request/answer counters, fault word).
/// They must be called with the main device current.
class IExpertHelperExchange {
public:
  virtual ~IExpertHelperExchange() = default;

  /// Most rows of one expert-split pass.
  static constexpr std::uint32_t kMaxRows = 64;
  /// Rows the vector expert kernels take for every expert format; wider
  /// passes are served only for Q4_K gate/up experts.
  static constexpr std::uint32_t kNarrowRows = 8;
  /// Value of the fault word after Abandon: not an error.
  static constexpr std::uint32_t kAbandoned = 0xFFFFFFFFU;

  /// True when `layer` has routed experts on the helper for an `rows`-row
  /// decode-sized pass. Pure host query; called per layer while recording.
  [[nodiscard]] virtual bool Serves(std::uint32_t layer,
                                    std::uint32_t rows) const noexcept = 0;

  /// Publishes `n` rows (`x` [n][hidden] F32, routing `ids`/`weights`) in the
  /// mailbox and raises the request counter; writes `ids_cold` = `ids` with
  /// the helper's experts replaced by -1. Enqueued on `stream`, capturable.
  virtual void Post(std::uint32_t layer, const float* x,
                    const std::int32_t* ids, const float* weights,
                    std::int32_t* ids_cold, std::uint32_t n,
                    hipStream_t stream) const = 0;
  /// Waits (spin kernel with timeout that sets the fault word) for the
  /// helper's answer to the latest request and adds its partial sums into
  /// `out` ([n][hidden]). Enqueued on `stream`, capturable.
  virtual void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
                       hipStream_t stream) const = 0;

  // ---- Wide passes (prefill chunks), F16 rows. Not captured. ----

  /// Rows the wide route was sized for (0: wide route off).
  [[nodiscard]] virtual std::uint32_t wide_rows() const noexcept = 0;
  [[nodiscard]] virtual bool ServesWide(std::uint32_t layer) const noexcept = 0;
  /// Like Post, for `n` F16 rows; masks the helper's experts in `ids` and
  /// zeroes their `weights` in place, and gathers the per-expert counts the
  /// helper's LaunchWide needs.
  virtual void PostWide(std::uint32_t layer, const __half* x_half,
                        std::int32_t* ids, float* weights, std::uint32_t n,
                        hipStream_t stream) = 0;
  /// Waits for the helper's answer to the wide request and adds its partial
  /// sums into `out`.
  virtual void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                           hipStream_t stream) const = 0;
};

/// What the main Executor holds: both roles. The ROCm `ExpertHelper`
/// implements both in one object; a helper on another vendor's device is an
/// `IExpertHelperDevice` for that vendor combined with the ROCm main-device
/// exchange over the shared mailbox, behind this same interface. The
/// Executor never learns which vendor the helper device is.
class IExpertHelper : public IExpertHelperDevice,
                      public IExpertHelperExchange {
public:
  ~IExpertHelper() override = default;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_HELPER_INTERFACE_HPP_
