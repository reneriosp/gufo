#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_exchange.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_interface.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_plan.hpp"

namespace gufo::models::qwen4exp::rocm {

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
class ExpertHelper final : public IExpertHelper {
public:

  struct Options {
    int device{-1};
    /// Hot experts per layer; 0 sizes them to the device's free memory.
    std::uint32_t hot_per_layer{0};
    /// Routing histogram (GUFO_EXPERT_STATS format) ranking each layer's
    /// experts; without one the lowest expert ids are taken.
    std::string hot_file;
    std::uint64_t reserve_bytes{std::uint64_t{4} << 30};
    /// A discrete helper card: count the helper's own memory (its fixed buffers and the quantized tier's scratch block,
    /// computed from the model's shape) out of the budget instead of guessing a reserve for it. `reserve_bytes` is then
    /// only the headroom the user asks for (0 by default on such a card).
    bool account_own_bytes{false};
    /// Planner only (MakePlan / MakePlanForBudget): leave out each layer's
    /// `skip_per_layer` top-ranked experts (the ones an earlier helper in a
    /// chain holds) and take the next `hot_per_layer` by the same ranking.
    /// 0 = plain top-ranked sets (single helper; plans unchanged).
    std::uint32_t skip_per_layer{0};
    /// Create only: rows of the wide route to come. Its scratch is allocated
    /// before the hot experts (a nearly full card cannot place it after them).
    /// The planner's share for it is in `reserve_bytes`.
    std::uint32_t wide_rows{0};
  };

  /// Copies the hot experts of every layer of `model` (resident on the
  /// current device) to `options.device`.
  /// With a `plan` (and the model's host `weights`), layers whose main-device
  /// copies were left out of the upload are filled from the model file.
  static std::unique_ptr<ExpertHelper> Create(
      const DeviceModel& model, const Options& options, std::string* error_msg,
      const ModelWeights* host = nullptr, const ExpertPlan* plan = nullptr,
      const ExpertPlan* drops = nullptr);
  /// Decides each layer's hot experts before the main device uploads
  /// anything, from the model's tensor shapes and the helper device's free
  /// memory (and `options`); with `free_main` the layers that can be served
  /// completely are marked freed (their hot experts never reach the main
  /// device). The main device must be current.
  static bool MakePlan(const ModelWeights& weights, const Options& options,
                       bool free_main, ExpertPlan* plan,
                       std::string* error_msg);
  /// Like MakePlan, for a helper device this class does not drive (the CUDA
  /// helper): the hot count comes from a plain byte budget,
  /// `free_bytes - options.reserve_bytes`, instead of a HIP memory query;
  /// `options.device` is not used. Ranking, ordering and the histogram file
  /// logic are MakePlan's.
  static bool MakePlanForBudget(const ModelWeights& weights,
                                const Options& options, bool free_main,
                                std::uint64_t free_bytes, ExpertPlan* plan,
                                std::string* error_msg);
  ~ExpertHelper() override;
  ExpertHelper(const ExpertHelper&) = delete;
  ExpertHelper& operator=(const ExpertHelper&) = delete;

  [[nodiscard]] int device() const noexcept override { return device_; }
  [[nodiscard]] std::uint32_t hot_per_layer() const noexcept override { return hot_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept override { return bytes_; }
  /// Pass executions started on the helper.
  [[nodiscard]] std::uint64_t launches() const noexcept override { return launched_; }
  /// Share of the histogram's picks the hot sets cover (0 without one).
  [[nodiscard]] double expected_share() const noexcept override { return share_; }
  /// True when `layer` has routed experts on the helper.
  [[nodiscard]] bool Serves(std::uint32_t layer,
                            std::uint32_t rows) const noexcept override {
    return exchange_->Serves(layer, rows);
  }
  /// The mailbox and the main-device exchange this helper works with (owned
  /// by it when made by Create).
  [[nodiscard]] ExpertMailbox& mailbox() const noexcept { return *mailbox_; }
  [[nodiscard]] ExpertExchange& exchange() const noexcept { return *exchange_; }

  // ---- Main device (call with it current, on the executor's stream) ----

  /// Publishes `n` rows (x, routing) and raises the request counter; writes
  /// `ids_cold` = `ids` with the helper's experts replaced by -1.
  void Post(std::uint32_t layer, const float* x, const std::int32_t* ids,
            const float* weights, std::int32_t* ids_cold, std::uint32_t n,
            hipStream_t stream) const override;
  /// Waits for the helper's answer to the latest request and adds its partial
  /// sums into `out` ([n][hidden]).
  void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
               hipStream_t stream) const override;

  // ---- Wide passes (prefill chunks), F16 rows ----

  /// Sizes the wide route for passes of up to `rows` rows.
  bool EnableWide(std::uint32_t rows, std::string* error_msg) override;
  [[nodiscard]] std::uint32_t wide_rows() const noexcept override {
    return exchange_->wide_rows();
  }
  [[nodiscard]] bool ServesWide(std::uint32_t layer) const noexcept override {
    return exchange_->ServesWide(layer);
  }
  /// Main device: like Post, for `n` F16 rows; masks the helper's experts in
  /// `ids` and zeroes their `weights` in place.
  void PostWide(std::uint32_t layer, const __half* x_half, std::int32_t* ids,
                float* weights, std::uint32_t n,
                hipStream_t stream) override;
  /// Host, once the post has completed (the main device's counts arrived):
  /// queues the helper's side of the layer (tile map from the counts the
  /// post gathered, experts, partial sums, answer).
  bool LaunchWide(std::uint32_t layer, std::uint32_t n,
                  std::string* error_msg) override;
  /// Main device: waits for the helper's answer and adds its partial sums.
  void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                   hipStream_t stream) const override;

  // ---- Host ----

  /// Runs (the first time two eager passes, then a captured graph) the
  /// helper's side of layers [lo, hi) for an `n`-row pass. Call once per
  /// execution of the main GPU's pass, before it.
  bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
              std::string* error_msg) override;
  /// Fails when a spin timed out since the last call, and resynchronizes the
  /// counters. Call after the main stream has drained.
  bool CheckFault(std::string* error_msg) override;
  /// The main device will not post the rest of the pass it launched (a
  /// cancelled batch): ends the helper's waits at once and resynchronizes.
  void Abandon() override;
  /// Drains the helper's stream.
  bool Synchronize(std::string* error_msg) override;
  /// Counts a finished pass; every 256th logs the share of decode picks the
  /// hot sets covered since the last log (stderr) and, with
  /// GUFO_EXPERT_DECODE_STATS=<file>, rewrites that file with the per-expert
  /// decode histogram (the GUFO_EXPERT_STATS format, usable as
  /// GUFO_EXPERT_HOT).
  void NotePass() override;
  /// Re-ranks each layer's experts by `scores` ([layer][expert]) and swaps up
  /// to `max_layers` layers' best improvements (at most `max_swaps` experts
  /// each) into the helper's memory; returns the experts swapped, -1 on an
  /// error. Both devices must be idle (after a synchronized pass).
  int Rebalance(std::span<const double> scores, std::uint32_t max_layers,
                std::uint32_t max_swaps, std::string* error_msg) override;

private:
  ExpertHelper() = default;
  static bool MakePlanImpl(
      const ModelWeights& weights, const Options& options, bool free_main,
      const std::function<bool(std::size_t*, std::string*)>& query_free,
      ExpertPlan* plan, std::string* error_msg);

  char* wide_region_{nullptr};  // EnableWide's buffers, carved from it
  std::size_t wide_region_bytes_{0};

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

  bool Body(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
            std::string* error_msg);

  // Destroyed last-to-first: the exchange before the mailbox it points into.
  std::unique_ptr<ExpertMailbox> owned_mailbox_;
  std::unique_ptr<ExpertExchange> owned_exchange_;
  ExpertMailbox* mailbox_{nullptr};
  ExpertExchange* exchange_{nullptr};
  int device_{-1};
  int main_device_{-1};
  std::uint32_t hot_{0};
  std::uint32_t layers_{0};
  std::uint32_t experts_{0};
  std::uint32_t used_{0};
  std::uint32_t hidden_{0};
  std::uint32_t ff_{0};
  std::size_t bytes_{0};
  std::size_t free_at_create_{0};  // the helper card's free memory before the helper's first allocation
  double share_{0};
  std::uint64_t timeout_ticks_{0};
  std::vector<bool> served_;
  std::vector<Layer> layer_;
  hipStream_t stream_{nullptr};
  // The mailbox as the helper device sees it.
  char* pinned_helper_{nullptr};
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
  // Expert -> local index (or -1) per layer (the main device's copy is the
  // exchange's).
  std::int32_t* map_helper_{nullptr};
  bool map_owned_{true};           // false: the map sits inside the one device region (allocations_[0])
  std::size_t arena_bytes_{0};     // size of that region (a discrete helper card)
  // Helper scratch.
  float* x_{nullptr};
  float* w_{nullptr};
  float* gate_e_{nullptr};
  float* down_e_{nullptr};
  std::int32_t* ids_hot_{nullptr};
  std::uint32_t* arrived_{nullptr};
  // Wide route: the helper's view of the wide mailbox and its scratch.
  char* wide_in_helper_{nullptr};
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

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXPERT_HELPER_HPP_
