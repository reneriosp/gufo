#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_

#include <hip/hip_fp16.h>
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
#include "src/models/qwen38_flash_next/kernels/rocm/expert_plan.hpp"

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
  /// With a `plan` (and the model's host `weights`), layers whose main-device
  /// copies were left out of the upload are filled from the model file.
  static std::unique_ptr<ExpertHelper> Create(
      const DeviceModel& model, const Options& options, std::string* error_msg,
      const ModelWeights* host = nullptr, const ExpertPlan* plan = nullptr);
  /// Decides each layer's hot experts before the main device uploads
  /// anything, from the model's tensor shapes and the helper device's free
  /// memory (and `options`); with `free_main` the layers that can be served
  /// completely are marked freed (their hot experts never reach the main
  /// device). The main device must be current.
  static bool MakePlan(const ModelWeights& weights, const Options& options,
                       bool free_main, ExpertPlan* plan,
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

  // ---- Wide passes (prefill chunks), F16 rows ----

  /// Sizes the wide route for passes of up to `rows` rows.
  bool EnableWide(std::uint32_t rows, std::string* error_msg);
  [[nodiscard]] std::uint32_t wide_rows() const noexcept { return wide_cap_; }
  [[nodiscard]] bool ServesWide(std::uint32_t layer) const noexcept {
    return wide_cap_ != 0 && layer < served_.size() && served_[layer];
  }
  /// Main device: like Post, for `n` F16 rows; masks the helper's experts in
  /// `ids` and zeroes their `weights` in place.
  void PostWide(std::uint32_t layer, const __half* x_half, std::int32_t* ids,
                float* weights, std::uint32_t n, hipStream_t stream);
  /// Host, once the post has completed (the main device's counts arrived):
  /// queues the helper's side of the layer (tile map from the counts the
  /// post gathered, experts, partial sums, answer).
  bool LaunchWide(std::uint32_t layer, std::uint32_t n, std::string* error_msg);
  /// Main device: waits for the helper's answer and adds its partial sums.
  void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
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
  std::size_t wide_waited_offset_{0};
  std::uint64_t wide_waited_logged_{0};
  std::uint64_t wide_calls_{0};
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
  /// Expert -> index in the main device's (possibly cold-only) tensors.
  std::int32_t* cold_main_{nullptr};
  std::int32_t* map_helper_{nullptr};
  // Helper scratch.
  float* x_{nullptr};
  float* w_{nullptr};
  float* gate_e_{nullptr};
  float* down_e_{nullptr};
  std::int32_t* ids_hot_{nullptr};
  std::uint32_t* arrived_{nullptr};
  // Wide route: pinned mailboxes and the helper's scratch.
  std::uint32_t wide_cap_{0};
  char* wide_in_{nullptr};       // pinned host
  char* wide_in_main_{nullptr};  // device views
  char* wide_in_helper_{nullptr};
  float* wide_out_{nullptr};  // pinned host
  float* wide_out_main_{nullptr};
  std::uint32_t* wide_counts_{nullptr};  // pinned, one per local expert
  std::uint32_t* wide_counts_main_{nullptr};
  std::int32_t* wide_tiles_host_{nullptr};  // pinned ring of tile maps
  std::size_t wide_tile_cap_{0};
  unsigned wide_ring_{0};
  __half* wx_{nullptr};
  float* ww_{nullptr};
  std::int32_t* wids_{nullptr};
  std::uint32_t* wcounts_{nullptr};
  std::int32_t* wbounds_{nullptr};
  std::int32_t* wcursors_{nullptr};
  std::int32_t* wrows_token_{nullptr};
  std::int32_t* wrows_slot_{nullptr};
  std::int32_t* wtiles_{nullptr};
  __half* wup_{nullptr};
  __half* wdown_{nullptr};
  float* wpartial_{nullptr};
  float* wzeros_{nullptr};
  float* wzero_gate_{nullptr};
  std::vector<void*> allocations_;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>,
           hipGraphExec_t>
      graphs_;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, bool>
      warmed_;
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
