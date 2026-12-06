#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STAGE_OBSERVER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STAGE_OBSERVER_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gufo::models::qwen4exp::rocm {

class DeviceModel;
class Executor;
class Session;

/// GUFO_CUDA_STAGE_OBSERVE=a:b runs layers [a,b) a second time on the CUDA layer stage (src/runtime/cuda/plugin/
/// layer_stage.cu) in shadow beside this executor and compares the residual rows leaving layer b-1 with the ones
/// this executor produced, per pass. It reads the executor's residual rows (device to pinned host, on the executor's
/// stream) and its rollbacks; it never writes anything the executor uses. A pass that is observed runs eagerly and
/// ends the layers a-1 and b-1 with a plain combine (no fused next mixer), so the residual is settled there.
/// Default off: Executor::observer_ stays null and the hooks cost one pointer test.
///   GUFO_CUDA_STAGE_LOG_EVERY=K  log every K-th observed pass (default 32), GUFO_CUDA_DEVICE selects the card.
class StageObserver {
public:
  /// Null when GUFO_CUDA_STAGE_OBSERVE is unset or the stage cannot be created (a line on stderr says why; the
  /// executor then runs as if the variable were unset).
  static std::unique_ptr<StageObserver> MaybeCreate(const DeviceModel& model,
                                                    std::uint32_t layer_begin,
                                                    std::uint32_t layer_end,
                                                    std::uint32_t max_context);
  ~StageObserver();
  StageObserver(const StageObserver&) = delete;
  StageObserver& operator=(const StageObserver&) = delete;

  [[nodiscard]] std::uint32_t first() const noexcept { return first_; }
  [[nodiscard]] std::uint32_t end() const noexcept { return end_; }

  /// Start of a trunk pass of `n` rows at `start_pos`. True: this pass is observed (the executor runs it eagerly
  /// and calls CaptureIn / CaptureOut / End). `prefill_rows_skipped`-style partial passes are not observed.
  bool Begin(const Session& session, std::uint32_t start_pos, std::uint32_t n,
             bool speculative, bool prefill);
  /// The shadow session is not at this pass's position: the executor calls Import() (via ObserverResync) before the pass.
  [[nodiscard]] bool NeedsResync() const noexcept { return needs_resync_; }
  /// First position whose K/V (and pooled block) rows the import must overwrite: everything below it is unchanged since
  /// the last import (0 after a desync).
  [[nodiscard]] std::uint32_t ResyncFrom() const noexcept { return resync_from_; }
  /// Device pointers of one layer's session state (null for state the layer kind does not have).
  struct LayerState {
    const float* conv;
    const float* state;
    const void* k;  // __half rows of kv_dim
    const void* v;
    const float* index_k;  // the raw key ring
    const void* block_k;   // __half rows of the indexer dim
  };
  struct State {
    std::uint32_t position{0}, blocks{0};
    std::uint32_t first_position{0}, first_block{0};
    std::uint32_t index_capacity{0};
    std::vector<LayerState> layers;  // [first, end)
  };
  /// Copies the executor's session state into the shadow session and moves it to `state.position`.
  void Import(const State& state);
  void Disable(const std::string& why);
  [[nodiscard]] bool Observing() const noexcept { return observing_; }
  /// Layer `il` is the one before the stage's first layer or its last layer: its combine must settle the residual.
  [[nodiscard]] bool CutAfter(std::uint32_t il) const noexcept {
    return observing_ && ((per_layer_ && il + 1 >= first_ && il < end_) ||
                          (sub_layer_ >= 0 && il == static_cast<std::uint32_t>(sub_layer_)));
  }
  /// Debugging modes (per layer, sub-layer, GUFO_CUDA_STAGE_EAGER=1) run the observed passes eagerly (and, for the first
  /// two, cut the fused combine, which changes the executor's arithmetic); otherwise observed decode passes replay from
  /// graphs with the capture copies recorded in them and the executor's results are unchanged.
  [[nodiscard]] bool ForceEager() const noexcept { return eager_; }
  /// GUFO_CUDA_STAGE_SUBLAYER=L (debugging): the intermediate buffers of layer L are compared too.
  [[nodiscard]] bool SubLayer(std::uint32_t il) const noexcept {
    return observing_ && sub_layer_ >= 0 && il == static_cast<std::uint32_t>(sub_layer_);
  }
  /// slot: 0 mixer output before the block, 1 block output, 2 residual after the block's combine, 3 FFN mixer output, 4 MoE
  /// block output; `width` floats per row.
  void CaptureSubFlat(std::uint32_t slot, const float* src, std::size_t floats, hipStream_t stream);
  void CaptureSub(std::uint32_t slot, const float* src, std::uint32_t n, std::uint32_t width, hipStream_t stream);
  /// GUFO_CUDA_STAGE_PER_LAYER=1 (debugging): the residual after every layer of the range is compared as well.
  [[nodiscard]] bool PerLayer() const noexcept { return observing_ && per_layer_; }
  void CaptureLayer(std::uint32_t il, const float* res, std::uint32_t n, hipStream_t stream);
  /// Residual rows entering layer first(), and leaving layer end()-1 (captured once the next mixer has settled the
  /// residual; rows below `first_row` are not valid).
  void CaptureIn(const float* res, std::uint32_t n, hipStream_t stream);
  void CaptureOut(const float* res, std::uint32_t n, hipStream_t stream,
                  std::uint32_t first_row = 0);
  /// The pass has finished (stream synchronized): shadow forward and comparison.
  void End(const Session& session);
  /// The pass failed or was cancelled.
  void Abort() noexcept;
  void Rollback(const Session& session, std::uint32_t keep);
  void Forget(const Session* session);

private:
  struct Impl;
  explicit StageObserver(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::uint32_t first_{0};
  std::uint32_t end_{0};
  bool observing_{false};
  bool per_layer_{false};
  bool eager_{false};
  bool needs_resync_{false};
  std::uint32_t resync_from_{0};
  int sub_layer_{-1};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_STAGE_OBSERVER_HPP_
