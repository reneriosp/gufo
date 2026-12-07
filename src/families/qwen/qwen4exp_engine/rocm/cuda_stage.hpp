#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_CUDA_STAGE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_CUDA_STAGE_HPP_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp::rocm {

class DeviceModel;

/// GUFO_CUDA_STAGE=a:b|auto: layers [a,b) of a qwen4exp model run on an NVIDIA
/// card (src/runtime/cuda/plugin/layer_stage.cu) as the middle stage of a
/// layer split. Two ROCm executors on one device hold the front [0,a)
/// (embedding, PLE) and the back [b,L) (head, MTP draft block); the residual
/// rows travel front -> pinned host memory -> this stage -> pinned host memory
/// -> back (docs/internal/cuda-backend-plan.md, section 13). One session.
class CudaLayerStage {
public:
  /// Where the stage goes and what it will cost.
  struct Plan {
    std::uint32_t first{0};
    std::uint32_t end{0};
    std::int32_t device_index{0};
    std::string card;            ///< NVIDIA device name
    std::uint64_t free_bytes{0}; ///< free VRAM measured before the stage exists
    std::uint64_t weights{0};    ///< estimated weight bytes of [first, end)
    std::uint64_t state{0};      ///< estimated session state (+ KV at max_context)
    std::uint64_t scratch{0};
    std::uint64_t reserve{0};
    std::uint64_t planned_total{0};
    /// Widest prefill chunk the stage takes in one call (GUFO_CUDA_STAGE_WIDE_ROWS, default 1024, 0 = no wide route)
    /// and the scratch estimate for it (already part of `scratch` / `planned_total`).
    std::uint32_t wide_rows{0};
    std::uint64_t wide_scratch{0};
  };

  /// `spec` is "auto" (the longest range counted back from the last layer that
  /// fits the card, less GUFO_CUDA_STAGE_RESERVE_MIB, default 64) or "a:b".
  /// Loads the plugin and reads the card's free memory; no allocation yet.
  /// False with a message in `error` when nothing fits or the build has no CUDA.
  [[nodiscard]] static bool MakePlan(const ModelWeights& weights,
                                     std::uint32_t max_context,
                                     std::uint32_t sessions, const char* spec,
                                     Plan* plan, std::string* error);
  /// Copies layers [plan.first, plan.end) of `mid` (a DeviceModel uploaded with
  /// exactly that slice, so the stage consumes the very bytes the ROCm engine
  /// would) to the card.
  [[nodiscard]] static std::unique_ptr<CudaLayerStage> Create(
      const DeviceModel& mid, const Plan& plan, std::uint32_t max_context,
      std::string* error);
  ~CudaLayerStage();
  CudaLayerStage(const CudaLayerStage&) = delete;
  CudaLayerStage& operator=(const CudaLayerStage&) = delete;

  [[nodiscard]] std::uint32_t first() const noexcept { return first_; }
  [[nodiscard]] std::uint32_t end() const noexcept { return end_; }
  [[nodiscard]] const std::string& card() const noexcept { return card_; }
  [[nodiscard]] std::uint64_t resident_bytes() const;

  /// The stage serves one front session. False (with a message) for a second.
  [[nodiscard]] bool Bind(const void* session, std::string* error);
  /// The front session is gone.
  void Forget(const void* session);
  /// The front session starts over at position 0.
  void Reset(const void* session);
  /// Runs the rows [start, start + n) of the bound session through the stage,
  /// in place: `rows` holds n residual rows of hc_dim floats on entry (leaving
  /// layer first()-1) and leaving layer end()-1 on return. More than 8 rows
  /// (a prompt chunk) take the plugin's wide route in slices of wide_rows();
  /// otherwise slices of at most 8 rows; `speculative` marks a verification
  /// pass (rollback rows kept). Thread-safe (one call at a time); it blocks
  /// until the rows are done, so a pipelined prefill calls it from its own
  /// thread.
  [[nodiscard]] bool Forward(const void* session, std::uint32_t start,
                             std::uint32_t n, bool speculative, float* rows,
                             std::string* error);
  /// One prompt chunk (97..wide_rows()) with overlapped copies: returns when
  /// the kernels are done; `rows` is complete after WaitOutput(slot).
  /// `next_rows`/`next_n` (may be null/0): the following chunk, uploaded
  /// meanwhile, once *next_ready is non-zero. Falls back to Forward() when the plugin or shape cannot.
  [[nodiscard]] bool ForwardOverlapped(const void* session, std::uint32_t start,
                                       std::uint32_t n, float* rows,
                                       const float* next_rows,
                                       std::uint32_t next_n,
                                       const std::uint32_t* next_ready,
                                       std::uint32_t slot,
                                       std::string* error);
  /// Thread-safe against a running ForwardOverlapped.
  [[nodiscard]] bool WaitOutput(std::uint32_t slot);
  /// Waits for all copies and drops a prefetched chunk.
  void Flush();
  /// Widest chunk of one wide call; 0 when the stage has no wide route.
  [[nodiscard]] std::uint32_t wide_rows() const noexcept { return wide_rows_; }
  /// Pins a host buffer (the hand-over residual rows) for the card's DMA; the
  /// buffer must be unregistered (or the stage destroyed) before it is freed.
  [[nodiscard]] bool RegisterHostBuffer(void* ptr, std::size_t bytes, std::string* error);
  /// Keeps the first `keep` rows of the last speculative Forward.
  [[nodiscard]] bool Rollback(const void* session, std::uint32_t keep,
                              std::string* error);

private:
  struct Impl;
  explicit CudaLayerStage(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::uint32_t first_{0};
  std::uint32_t end_{0};
  std::uint32_t wide_rows_{0};
  std::string card_;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_CUDA_STAGE_HPP_
