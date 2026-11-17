#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

/// Expert split: a second GPU holds a copy of each layer's hottest routed
/// experts and computes them while the main GPU computes the rest.
///
/// Per layer of a decode-sized pass (at most kMaxRows rows) the main GPU
/// publishes the layer's MoE input rows and routing in pinned host memory and
/// raises a request counter (Post). It runs the experts the helper does not
/// hold, with the helper's picks masked as inactive slots, then waits for the
/// helper's weighted partial sums and adds them (WaitAdd). The helper's graph
/// for the same layers spins on the request counter, runs its experts on the
/// copied rows and raises the answer counter. Both counters live in pinned
/// memory and only grow: a request is pending while requests > answers, so a
/// pass that ends early cannot desynchronize later ones. Every spin has a
/// timeout that sets `fault` instead of hanging the GPU.
class ExpertHelper {
public:
  static constexpr std::uint32_t kMaxRows = 64;
  /// Rows the vector expert kernels take for every expert format; wider
  /// passes are served only for Q4_K gate/up experts.
  static constexpr std::uint32_t kNarrowRows = 8;
  /// Value of the fault word after Abandon: not an error.
  static constexpr std::uint32_t kAbandoned = 0xFFFFFFFFU;

  struct Options {
    int device{-1};
    /// Hot experts per layer; 0 sizes them to the device's free memory.
    std::uint32_t hot_per_layer{0};
    /// Routing histogram (GUFO_EXPERT_STATS format) ranking each layer's
    /// experts; without one the lowest expert ids are taken.
    std::string hot_file;
    std::uint64_t reserve_bytes{std::uint64_t{4} << 30};
  };

  /// Copies the hot experts of every layer of `model` (resident on the
  /// current device) to `options.device`.
  static std::unique_ptr<ExpertHelper> Create(const DeviceModel& model,
                                              const Options& options,
                                              std::string* error_msg);
  ~ExpertHelper();
  ExpertHelper(const ExpertHelper&) = delete;
  ExpertHelper& operator=(const ExpertHelper&) = delete;

  [[nodiscard]] int device() const noexcept { return device_; }
  [[nodiscard]] std::uint32_t hot_per_layer() const noexcept { return hot_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// Pass executions started on the helper.
  [[nodiscard]] std::uint64_t launches() const noexcept { return launched_; }
  /// Share of the histogram's picks the hot sets cover (0 without one).
  [[nodiscard]] double expected_share() const noexcept { return share_; }
  /// True when `layer` has routed experts on the helper.
  [[nodiscard]] bool Serves(std::uint32_t layer,
                            std::uint32_t rows) const noexcept {
    return layer < served_.size() && served_[layer] &&
           (rows <= kNarrowRows || wide_ok_[layer]);
  }

  // ---- Main device (call with it current, on the executor's stream) ----

  /// Publishes `n` rows (x, routing) and raises the request counter; writes
  /// `ids_cold` = `ids` with the helper's experts replaced by -1.
  void Post(std::uint32_t layer, const float* x, const std::int32_t* ids,
            const float* weights, std::int32_t* ids_cold, std::uint32_t n,
            hipStream_t stream) const;
  /// Waits for the helper's answer to the latest request and adds its partial
  /// sums into `out` ([n][hidden]).
  void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
               hipStream_t stream) const;

  // ---- Host ----

  /// Runs (the first time two eager passes, then a captured graph) the
  /// helper's side of layers [lo, hi) for an `n`-row pass. Call once per
  /// execution of the main GPU's pass, before it.
  bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
              std::string* error_msg);
  /// Fails when a spin timed out since the last call, and resynchronizes the
  /// counters. Call after the main stream has drained.
  bool CheckFault(std::string* error_msg);
  /// The main device will not post the rest of the pass it launched (a
  /// cancelled batch): ends the helper's waits at once and resynchronizes.
  void Abandon();
  /// Drains the helper's stream.
  bool Synchronize(std::string* error_msg);
  /// Counts a finished pass; every 256th logs the share of decode picks the
  /// hot sets covered since the last log (stderr) and, with
  /// GUFO_EXPERT_DECODE_STATS=<file>, rewrites that file with the per-expert
  /// decode histogram (the GUFO_EXPERT_STATS format, usable as
  /// GUFO_EXPERT_HOT).
  void NotePass();
  /// Re-ranks each layer's experts by `scores` ([layer][expert]) and swaps up
  /// to `max_layers` layers' best improvements (at most `max_swaps` experts
  /// each) into the helper's memory; returns the experts swapped, -1 on an
  /// error. Both devices must be idle (after a synchronized pass).
  int Rebalance(std::span<const double> scores, std::uint32_t max_layers,
                std::uint32_t max_swaps, std::string* error_msg);

private:
  ExpertHelper() = default;

  struct Layer {
    void* gate{nullptr};
    void* up{nullptr};
    void* down{nullptr};
    int gate_type{0};
    int down_type{0};
    /// The full tensors on the main device, and the bytes of one expert.
    const void* source[3]{nullptr, nullptr, nullptr};
    std::size_t slab[3]{0, 0, 0};
  };
  struct Mailbox;  // pinned memory shared by both devices

  bool Body(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
            std::string* error_msg);

  int device_{-1};
  int main_device_{-1};
  std::uint32_t hot_{0};
  std::uint32_t layers_{0};
  std::uint32_t experts_{0};
  std::uint32_t used_{0};
  std::uint32_t hidden_{0};
  std::uint32_t ff_{0};
  std::size_t bytes_{0};
  double share_{0};
  std::uint64_t timeout_ticks_{0};
  std::vector<bool> served_;
  std::vector<bool> wide_ok_;  // Q4_K gate/up: more than 8 rows allowed
  std::uint32_t* arrived_main_{nullptr};
  std::vector<Layer> layer_;
  hipStream_t stream_{nullptr};
  // Pinned memory and its two device views.
  char* pinned_{nullptr};
  char* pinned_main_{nullptr};
  char* pinned_helper_{nullptr};
  std::size_t flags_offset_{0};
  std::size_t mailbox_offset_{0};
  std::size_t mailbox_stride_{0};
  std::size_t out_offset_{0};
  std::size_t fault_offset_{0};
  std::size_t picks_offset_{0};
  std::size_t waited_offset_{0};
  std::uint64_t waited_logged_{0};
  double ticks_per_us_{100.0};
  std::uint64_t passes_{0};
  std::uint64_t launched_{0};
  std::vector<std::uint32_t> logged_;
  /// Decayed decode picks per expert: what the hot sets are re-ranked by.
  std::vector<double> scores_;
  bool adapt_{false};
  void* swap_staging_{nullptr};
  std::vector<std::int32_t> hot_flags_;  // expert -> local index, per layer
  std::string decode_stats_path_;
  // Expert -> local index (or -1) per layer, one copy per device.
  std::int32_t* map_main_{nullptr};
  std::int32_t* map_helper_{nullptr};
  // Helper scratch.
  float* x_{nullptr};
  float* w_{nullptr};
  float* gate_e_{nullptr};
  float* down_e_{nullptr};
  std::int32_t* ids_hot_{nullptr};
  std::uint32_t* arrived_{nullptr};
  std::vector<void*> allocations_;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>,
           hipGraphExec_t>
      graphs_;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, bool>
      warmed_;
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
