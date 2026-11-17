#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/session_mode.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/core/hip/lazy_buffer.hpp"
#include "src/families/qwen/kernels/ops/token.hpp"
#include "src/families/qwen/vision/device_input.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/expert_helper.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

/// Makes `device` the calling thread's HIP device for the scope (layer
/// split); a negative device leaves the thread alone.
class ScopedDevice {
public:
  explicit ScopedDevice(int device) {
    if (device < 0)
      return;
    if (hipGetDevice(&previous_) == hipSuccess && previous_ != device &&
        hipSetDevice(device) == hipSuccess)
      restore_ = true;
  }
  ~ScopedDevice() {
    if (restore_)
      (void)hipSetDevice(previous_);
  }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;

private:
  int previous_{-1};
  bool restore_{false};
};

class Executor;
class SnapshotAllocator;
struct ArgmaxCandidate;
struct SnapshotHeader;
struct SnapshotRegistry;
struct SnapshotLineage;
struct PrefillCheckpoint;

struct SnapshotBlock;
struct SnapshotChunk;

/// Mutable checkpoint state is copied immediately; committed rows borrow
/// append-only device storage until a rewind needs their shared device copy.
/// Byte readers assemble the payload under the same lock used by writers.
class SnapshotState {
public:
  void Materialize() const;
  [[nodiscard]] std::uint64_t DeviceBytes() const;

private:
  friend class Executor;
  friend class Session;
  friend struct SnapshotRegistry;
  struct Saved {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::shared_ptr<const SnapshotChunk> chunk;
  };
  struct Region {
    void* device;
    std::uint8_t* host;
    std::uint64_t bytes;
    std::uint64_t live_bytes;
    std::uint64_t pending_bytes;
    std::uint64_t row_bytes;
    bool draft;
    bool pooled;
    std::vector<Saved> saved;
  };
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks,
                bool detach = true) const;
  /// Materialize with the registry mutex already held.
  void MaterializeLocked() const;
  std::shared_ptr<SnapshotRegistry> registry_;
  std::shared_ptr<const SnapshotLineage> lineage_;
  std::shared_ptr<void> storage_;
  mutable std::vector<Region> regions_;
  std::uint8_t* payload_ = nullptr;
  mutable std::shared_ptr<void> mutable_storage_;
  std::uint8_t* mutable_device_ = nullptr;
  std::uint64_t mutable_offset_ = 0;
  std::uint64_t mutable_bytes_ = 0;
  // The other small non-row regions (indexer ring, draft state, kept rows),
  // also frozen on the device until a byte reader needs them. Copying them
  // into untouched pageable payload pages cost several ms per capture.
  struct Extra {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint8_t* device;
  };
  mutable std::vector<Extra> extras_;
  mutable std::shared_ptr<void> extra_storage_;
  std::uint64_t extra_bytes_ = 0;
};

/// Per-sequence state on the device: recurrent SSM state, KV and indexer
/// caches, PLE conv history, plus the host-side n-gram window. A
/// speculative forward additionally keeps per-token snapshots of every
/// recurrent buffer so the batch can be cut back to its accepted prefix.
class Session {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool mtp_enabled() const noexcept {
    return back_ ? back_->mtp_enabled_ : mtp_enabled_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  /// Layer split: the session holding the state of `layer`, and the one
  /// holding the draft block (this session without a split).
  [[nodiscard]] Session& Holder(std::uint32_t layer);
  [[nodiscard]] const Session& Holder(std::uint32_t layer) const;
  [[nodiscard]] Session& Draft() { return back_ ? *back_ : *this; }
  [[nodiscard]] const Session& Draft() const { return back_ ? *back_ : *this; }
  /// Drops every token; the next Forward starts at position 0. Cache slot
  /// reassignment may retain bounded MTP scratch and its recorded graphs.
  void Reset(bool reuse_mtp = false);
  void SetCancellationCheck(std::function<bool()> check);
  [[nodiscard]] bool CheckCancellation(std::string* error) const;
  [[nodiscard]] bool Cancelled() const noexcept { return cancelled_; }
  [[nodiscard]] std::uint64_t MutationEpoch() const noexcept {
    return mutation_epoch_;
  }
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;
  /// Backs the demand-paged KV buffers (GUFO_PAGED_KV) for the first
  /// `rows` trunk positions and `draft_rows` draft positions; zero leaves
  /// that side alone. A no-op, and cheap, when paging is off or the rows are
  /// already backed. Call before anything writes or reads those rows.
  [[nodiscard]] bool EnsureKv(std::uint32_t rows, std::uint32_t draft_rows,
                              std::string* error);
  /// Returns every paged KV page to the system and forgets what was backed.
  /// The caller must have preserved or retired anything that still reads the
  /// rows. The next EnsureKv maps again. No-op when paging is off.
  void ReleaseKv();
  /// Physical bytes behind the paged KV buffers; zero when paging is off.
  [[nodiscard]] std::size_t PagedKvMappedBytes() const noexcept;

  /// Partial swap (docs: gufo-preemption-plan.md, section 13). Writes the
  /// tail of every paged KV buffer, about `release_bytes` of them in all, to
  /// `file` and returns those pages to the system; the rest of the session
  /// (recurrent state, the head of the KV) stays resident. Nothing may touch
  /// the session until SwapInKv. Returns the bytes released and the bytes
  /// that were mapped, or {0, 0} with `error` set and nothing changed.
  struct KvSwapOut {
    std::size_t released_bytes{0};
    std::size_t mapped_bytes{0};
  };
  [[nodiscard]] KvSwapOut SwapOutKvTail(std::size_t release_bytes,
                                        const std::string& file,
                                        std::string* error);
  /// Maps the released pages again and reads their contents back. kNoMemory
  /// leaves the session swapped out (retry later); kFailed means the saved
  /// data could not be read and the session's KV is no longer valid.
  enum class KvSwapIn { kRestored, kNoMemory, kFailed };
  [[nodiscard]] KvSwapIn SwapInKv(const std::string& file, std::string* error);
  [[nodiscard]] bool kv_swapped() const noexcept { return !kv_swap_.empty(); }
  [[nodiscard]] bool paged_kv() const noexcept { return !paged_kv_.empty(); }
  /// PLE rows this session has gathered, including prefetches, since creation.
  [[nodiscard]] NgramTotals NgramRowTotals() const noexcept {
    return ngram_counters_.Load();
  }
  [[nodiscard]] bool OwnsSnapshot(
      const SnapshotState& snapshot) const noexcept {
    return snapshots_ == snapshot.registry_;
  }
  void ConfigureVision(std::shared_ptr<const qwen::vision::Prompt> prompt,
                       std::shared_ptr<qwen::vision::Encoder> encoder,
                       hipStream_t stream);
  void PrepareVision(hipStream_t stream);
  void RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                           hipStream_t stream);
  [[nodiscard]] const qwen::vision::RopeLayout& VisionLayout() const noexcept {
    return vision_input_.layout();
  }

private:
  friend class Executor;
  friend struct ExecutorTestAccess;  // eager/replay checks in GPU tests
  friend struct PrefillCheckpoint;
  friend class gufo::models::qwen38_flash_next::ContinuationAdapter;
  Session() = default;

  struct LinearState {
    float* conv_state{nullptr};    ///< [kernel-1][channels]
    float* state{nullptr};         ///< [v_heads][d][d]
    RollbackRows conv_snapshots;   ///< [max_spec-1][kernel-1][channels]
    RollbackRows state_snapshots;  ///< [max_spec-1][v_heads][d][d]
  };
  struct AttentionState {
    const qwen::vision::DeviceRope* rope{nullptr};
    __half* k_cache{nullptr};  ///< [max_context][kv_heads*d]
    __half* v_cache{nullptr};  ///< [max_context][kv_heads*d]
    float* index_k{nullptr};   ///< [index_capacity_][indexer_dim] raw ring
    __half* block_k{nullptr};  ///< [max_context/ratio][indexer_dim]
  };
  /// Per-launch values the kernels read from device memory, so a captured
  /// graph replays at any position.
  struct Control {
    std::uint32_t position;      ///< first position of the trunk batch
    std::uint32_t blocks;        ///< indexer blocks pooled so far
    std::uint32_t mtp_position;  ///< first position of the draft batch
    std::int32_t hidden_row;     ///< kept trunk row the draft reads, or -1
    std::uint32_t mtp_blocks;    ///< complete predictor indexer blocks
  };
  struct MtpState {
    __half* k_cache{nullptr};
    __half* v_cache{nullptr};
    float* index_k{nullptr};
    __half* block_k{nullptr};
    std::uint32_t blocks{0};
    float* h{nullptr};  ///< [hc_dim] wide residual handed to the next draft
    float* target_hidden{nullptr};  ///< last max_speculative trunk rows
    std::uint32_t position{0};
    bool residual_valid{false};
    /// The request's draft table (draft_vocab.hpp):
    /// speculative::kDraftVocabExtraRows output() rows and their token IDs, -1
    /// for an empty slot.
    std::uint8_t* draft_rows{nullptr};
    std::int32_t* draft_ids{nullptr};
  };

  /// Layer split: the session state of the layers on the back executor's
  /// device (and the draft block, and the head). Null without a split.
  std::unique_ptr<Session> back_;
  mutable bool cancelled_{false};
  std::uint64_t mutation_epoch_{0};
  const Executor* owner_{nullptr};
  qwen::vision::DeviceInput vision_input_;
  std::uint32_t max_context_{0};
  bool mtp_enabled_{false};
  std::uint32_t index_capacity_{0};  ///< power-of-two raw indexer ring rows
  std::uint32_t position_{0};
  /// Dynamic YaRN: the factor this session's cached keys are rotated with,
  /// and the rope constants its rope launches use for it.
  float yarn_factor_{1.0F};
  YarnRope yarn_rope_{};
  ContinuationHooks* continuation_hooks_{nullptr};
  std::vector<LinearState> linear_;
  std::vector<AttentionState> attention_;
  float* ple_history_{nullptr};  ///< [PleConvHistory()][hc_dim]
  RollbackRows ple_snapshots_;   ///< [max_spec-1][PleConvHistory()][hc_dim]
  NgramHistory ngram_;
  std::vector<NgramHistory> ngram_snapshots_;
  // Prefetches count against the const session that will consume them.
  mutable NgramCounters ngram_counters_;
  std::uint32_t spec_base_{0};    ///< position before the speculative batch
  std::uint32_t spec_tokens_{0};  ///< tokens of the pending speculative batch
  MtpState mtp_;
  Control* control_{nullptr};
  std::uint32_t blocks_{0};  ///< host shadow of Control::blocks
  /// Captured decode graphs by batch shape, and the shapes that ran eagerly
  /// once (the GEMM tier's arena must be grown before capture).
  std::unordered_map<std::uint64_t, hipGraphExec_t> graphs_;
  std::unordered_set<std::uint64_t> warmed_;
  std::vector<void*> allocations_;
  std::size_t allocated_bytes_{0};
  /// A demand-paged buffer: `buffer` spans the full context, and holds
  /// `row_bytes` for every `positions_per_row` positions plus `extra_rows`.
  struct PagedKv {
    std::unique_ptr<hip::LazyBuffer> buffer;
    std::size_t row_bytes{0};
    std::uint32_t positions_per_row{1};
    std::uint32_t extra_rows{0};
    bool draft{false};
  };
  std::vector<PagedKv> paged_kv_;
  std::uint32_t kv_ready_{0};        ///< trunk rows backed, slack included
  std::uint32_t kv_ready_draft_{0};  ///< draft rows backed, slack included
  /// While swapped out (SwapOutKvTail): per paged buffer, the bytes kept and
  /// the bytes that were mapped, and the backed rows to restore.
  struct KvSwapEntry {
    std::size_t kept_bytes{0};
    std::size_t mapped_bytes{0};
  };
  std::vector<KvSwapEntry> kv_swap_;
  std::uint32_t kv_swap_ready_{0};
  std::uint32_t kv_swap_ready_draft_{0};
  std::size_t rollback_bytes_{0};
  std::function<bool()> is_cancelled_;
  std::vector<float*> rollback_allocations_;
  std::uint32_t rollback_depth_{0};
  void TrimRollback(std::uint32_t depth) noexcept;
  mutable std::shared_ptr<SnapshotRegistry> snapshots_;
  mutable std::shared_ptr<const SnapshotLineage> snapshot_lineage_;
  mutable std::uint32_t snapshot_position_{0};
  mutable std::uint32_t snapshot_mtp_position_{0};
  void PreserveSnapshots(std::uint32_t position,
                         std::uint32_t mtp_position) const;
};

/// A frozen mutable frontier with append-only caches owned by its live session.
/// It is consumed before another forward can reuse the checkpoint arena.
struct PrefillCheckpoint {
  ~PrefillCheckpoint();
  std::unique_ptr<Session> state;
  Session* source = nullptr;
  std::uint32_t tokens = 0;
  std::uint32_t hidden_rows = 0;
  std::vector<float> logits;
};

/// Runs the trunk graph on the GPU for one session at a time. Buffers are
/// sized once for `max_batch` tokens; longer prompts are fed in chunks.
class Executor {
public:
  /// Dynamic YaRN (with a configured YaRN factor): a session runs unscaled
  /// while it fits the native context and takes the smallest whole factor
  /// covering its positions past it, up to the configured one; its cached
  /// keys are re-rotated when the factor changes.
  [[nodiscard]] bool DynamicYarn() const noexcept { return dynamic_yarn_; }
  [[nodiscard]] float YarnLevelFor(std::size_t end_position) const noexcept;
  [[nodiscard]] float YarnFactor(const Session& s) const noexcept {
    return s.yarn_factor_;
  }
  bool SetYarnFactor(Session& s, float factor, std::string* error_msg);
  /// After a restore: the session's keys are rotated with `factor`.
  void AdoptYarnFactor(Session& s, float factor);
  /// Writes `count` key rows from `first` as the native rotation would have
  /// written them, for a session whose factor is not 1. `pooled` selects the
  /// indexer block layout; `destination` holds only the requested rows.
  void CopyNativeKeys(const Session& s, const __half* rows, std::uint32_t first,
                      std::uint32_t count, bool pooled,
                      const qwen::vision::DeviceRope* rope, __half* destination,
                      hipStream_t stream) const;

  struct Options {
    std::uint32_t max_batch{1};
    /// Rows of logits (and hidden states) a Forward call may return.
    std::uint32_t max_logit_rows{1};
    /// Longest speculative batch; bounds the recurrent snapshot storage.
    std::uint32_t max_speculative{1};
    /// Largest session context. Zero selects the native context; values
    /// above it require YaRN (Config::MaxContextLength()).
    std::uint32_t max_context{0};
    /// Layer split only: rows a prefill Forward of the front executor may
    /// take. Larger than max_batch (the rows one pass holds in scratch), it
    /// runs as several passes whose back halves overlap the next front
    /// pass. Zero: max_batch.
    std::uint32_t pipeline_rows{0};
  };

  ~Executor();
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  [[nodiscard]] static std::unique_ptr<Executor> Create(
      const DeviceModel& model, NgramTable* ngram, Options options,
      std::string* error_msg = nullptr);

  /// Layer split across two devices. This executor holds the first layers
  /// (DeviceSlice::end) and the embedding; `back` holds the rest, the head and
  /// the draft block on its own device. Every Forward runs the front layers,
  /// hands the residual rows to `back` through pinned host memory, and
  /// returns what `back` produces. Concurrent decode batches, wide
  /// verification, prefill checkpoints, snapshots, the NPU and image prompts
  /// are not available while split.
  [[nodiscard]] bool SetBack(std::unique_ptr<Executor> back,
                             std::string* error_msg);
  /// A second back executor for prefill passes (see back_prefill_).
  [[nodiscard]] bool SetPrefillBack(std::unique_ptr<Executor> back,
                                    std::string* error_msg);
  [[nodiscard]] bool split() const noexcept { return back_ != nullptr; }
  /// Expert split (expert_helper.hpp): a second device computes each layer's
  /// hottest routed experts during decode-sized passes. An alternative to the
  /// layer split, not combined with it.
  [[nodiscard]] bool SetExpertHelper(std::unique_ptr<ExpertHelper> helper,
                                     std::string* error_msg);
  [[nodiscard]] const ExpertHelper* expert_helper() const noexcept {
    return helper_.get();
  }
  [[nodiscard]] int device_id() const noexcept {
    return model_->slice().device;
  }
  /// This executor's sessions carry the PLE convolution history.
  [[nodiscard]] bool HasPle() const noexcept {
    return config().ple_layer >= 0 &&
           static_cast<std::uint32_t>(config().ple_layer) >=
               std::min(model_->slice().first, config().num_layers) &&
           static_cast<std::uint32_t>(config().ple_layer) <
               std::min(model_->slice().end, config().num_layers);
  }
  [[nodiscard]] const DeviceModel& model() const noexcept { return *model_; }

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      core::SessionMode mode, std::uint32_t max_context,
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool EnsureRollback(Session& session, std::uint32_t depth,
                                    std::string* error_msg) const;
  [[nodiscard]] std::size_t SessionBytes(
      core::SessionMode mode, std::uint32_t max_context,
      std::uint32_t rollback_depth) const noexcept;
  [[nodiscard]] std::size_t DeferredScratchBytes() const;

  /// Two-bank prefill (ported from the fork): two equal halves of a wide
  /// prompt chunk run layer by layer in lock-step, so the NPU computes one
  /// half's projections while the GPU runs the other half's layer.
  /// True while a pass starting now may use the NPU, so a failure during it
  /// may be one the NPU caused.
  [[nodiscard]] bool NpuMayRun() const;
  /// After an NPU pass has finished: true, with `error_msg` set, when the NPU
  /// failed during it or a conversion kernel flagged an invalid input or
  /// result. A flagged pass marks the NPU failed, so the GPU takes over.
  [[nodiscard]] bool NpuPassFailed(std::string* error_msg) const;
  /// Retry of a faulted NPU prefill chunk. SaveRetryBackup copies what a
  /// chunk adds to instead of overwriting (each linear layer's recurrent and
  /// conv state, the PLE conv history and the host n-gram history). K/V rows,
  /// the indexer ring, pooled blocks and logits are rewritten by a rerun and
  /// are not part of it. After a failed pass RestoreRetryBackup puts the state
  /// back so the same chunk can run again on the GPU path. The buffer is
  /// allocated on first use; when that fails the chunk simply has no retry.
  [[nodiscard]] bool SaveRetryBackup(Session& session,
                                     std::string* error_msg) const;
  [[nodiscard]] bool RestoreRetryBackup(Session& session,
                                        std::string* error_msg) const;
  /// Gives the buffer back (the NPU is off for the rest of the process).
  void ReleaseRetryBackup() const;
  /// Chunks that were rerun on the GPU after an NPU fault (process total).
  [[nodiscard]] static std::uint64_t GpuRetries() noexcept;
  [[nodiscard]] bool CanForwardPair(const Session& session, std::size_t n,
                                    std::uint32_t n_logits, std::uint32_t* n_a,
                                    std::uint32_t* n_b) const;
  [[nodiscard]] bool ForwardPair(Session& session,
                                 std::span<const std::int32_t> tokens,
                                 std::uint32_t n_logits, float* logits,
                                 std::string* error_msg);

  enum class ForwardMode { kDecode, kVerify, kPrefill };
  /// Commits checkpoint slot 0 on first use. False when the device lacks
  /// headroom for it; the caller then captures at a pass boundary.
  [[nodiscard]] bool ReservePrefillCheckpoint(const Session& session) const;
  /// A view of `session` after `prefix` rows of the pass over `tokens`,
  /// filled by the Forward that runs it. Each of a pass's checkpoints takes
  /// its own `slot` (below kMaxPassCheckpoints) of executor storage, which
  /// the next pass overwrites: consume the view before it. `previous` is the
  /// prefix of the pass's preceding checkpoint (zero for the first), so the
  /// view keeps the hidden rows a pass starting there would. Slot 0 requires
  /// ReservePrefillCheckpoint and is counted in DeferredScratchBytes; the
  /// others are allocated when a pass first needs them and fail (returning
  /// null) without device headroom.
  [[nodiscard]] std::unique_ptr<PrefillCheckpoint> MakePrefillCheckpoint(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t prefix, std::string* error_msg, std::uint32_t slot = 0,
      std::uint32_t previous = 0) const;
  /// Returns the storage of checkpoint slots above 0 to the snapshot pool.
  void ReleasePassCheckpointStorage() const noexcept;

  /// Appends `tokens` (at most max_batch) to the session and returns the
  /// logits of the last `n_logits` tokens in `logits` (n_logits * vocab
  /// floats, host memory). A null `logits` keeps the rows on the GPU for
  /// verification. The final wide residual of those tokens stays on
  /// the device for MtpForward. kVerify permits Rollback (at most
  /// max_speculative rows). kPrefill uses consistent prompt arithmetic at
  /// every chunk width. A kPrefill call may name the `next` chunk of the same
  /// prompt: once its own n-gram rows have arrived it starts reading the
  /// next chunk's, so that read overlaps this chunk's layers. The rows are
  /// used only if the next batch has exactly those tokens.
  [[nodiscard]] bool Forward(
      Session& session, std::span<const std::int32_t> tokens,
      std::uint32_t n_logits, float* logits, ForwardMode mode,
      std::string* error_msg,
      std::span<PrefillCheckpoint* const> checkpoints = {},
      std::span<const std::int32_t> next = {}) const;

  /// Layer boundaries for splitting a prefill pass into at most `groups`
  /// groups of about equal depth, never before the PLE layer has read its
  /// n-gram rows: its table read uses buffers a decode would reuse.
  [[nodiscard]] std::vector<std::uint32_t> LayerHookBoundaries(
      std::size_t groups) const;
  /// During kPrefill passes, after each layer in `after_layers` (ascending,
  /// from LayerHookBoundaries), call `between` with the pass's cross-layer
  /// rows parked and its deferred work set aside. `between` may decode other
  /// sessions; every layer of the pass keeps its unsplit arithmetic. An
  /// empty hook disables the split.
  void SetLayerHook(std::vector<std::uint32_t> after_layers,
                    std::function<void()> between) const {
    hook_layers_ = std::move(after_layers);
    hook_ = std::move(between);
  }

  struct BatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    bool speculative;
  };
  /// Packs independent decode chains for shared projections. Every chain
  /// keeps its own recurrent/KV state and the decode arithmetic (<=8 rows).
  /// Logit rows remain in batch order until SelectBatchLogits is called.
  [[nodiscard]] bool ForwardBatch(std::span<const BatchItem> items,
                                  std::string* error_msg) const;
  [[nodiscard]] bool SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                       float* logits,
                                       std::string* error_msg) const;
  /// Rows a single session may verify at once when every proposal after the
  /// anchor is copied from its history (ForwardWide), or 0 without MTP.
  static constexpr std::uint32_t kWideRows = 64;
  /// Every decode route, wide copy verification and batched MTP chains
  /// included, stays below this row of the shared scratch; a layer hook
  /// parks these rows of the prefill pass it interrupts.
  static constexpr std::uint32_t kHookParkedRows = kWideRows;
  [[nodiscard]] std::uint32_t max_copy_rows() const noexcept {
    // Wide verification runs through the batch path, which a split lacks.
    return has_mtp() && back_ == nullptr
               ? std::min({kWideRows, options_.max_batch, copy_rows_cap_})
               : 0;
  }
  /// Caps max_copy_rows() before any session is created, so the wide
  /// rollback rows fit beside the configured sessions.
  void LimitCopyRows(std::uint32_t rows) noexcept {
    copy_rows_cap_ = rows;
    if (back_ != nullptr)
      back_->copy_rows_cap_ = rows;
  }
  /// Whether a sampled verification of `rows` rows can stay compact.
  [[nodiscard]] static bool CanCompactWideVerification(
      const sampling::SamplerState& sampler, std::size_t rows);
  /// Verifies one session's chain of up to max_copy_rows() tokens in one
  /// pass. The shared projections read their weights once for every row;
  /// recurrent state, attention and PLE run as consecutive segments of at
  /// most eight rows, so every row has the arithmetic of an ordinary
  /// verification. Logit rows are selected as after ForwardBatch, and
  /// Rollback() cuts the chain back to any kept prefix.
  [[nodiscard]] bool ForwardWide(Session& session,
                                 std::span<const std::int32_t> tokens,
                                 std::string* error_msg) const;
  /// Moves kept trunk hidden row `row` to row 0 (the draft block caught up
  /// to it, so the rows before it are no longer needed).
  [[nodiscard]] bool KeepHiddenRow(Session& session, std::uint32_t row,
                                   std::string* error_msg) const;
  [[nodiscard]] bool ReadVerificationRows(std::uint32_t row,
                                          std::span<float> logits,
                                          std::string* error_msg) const;

  /// Keeps the first `keep` (1..n) tokens of the last speculative batch and
  /// discards the rest. If `logits` is supplied, copies the kept frontier
  /// into it using the same synchronization as rollback.
  [[nodiscard]] bool Rollback(Session& session, std::uint32_t keep,
                              std::string* error_msg,
                              float* logits = nullptr) const;

  /// Runs the draft block over `tokens` (at most max_batch) at the session's
  /// MTP position. The hidden input of token i is the trunk residual of row
  /// `hidden_row + i` of the last Forward batch, or, with hidden_row < 0
  /// (single token), the draft block's own residual from the previous call.
  /// Only requested outputs are computed. Production requests a greedy
  /// token or compact candidate logits. Catch-up skips the output head
  /// when only the draft state is needed.
  struct MtpOutput {
    std::int32_t* token{nullptr};
    /// With `token`: the draft head's softmax probability of it.
    float* confidence{nullptr};
    MtpCandidateLogits* candidates{nullptr};
    MtpTrace* trace{nullptr};  ///< final-row diagnostic; disables graph capture
    /// Prefill and headless steps need only persistent KV. A full forward with
    /// known trunk hidden rows is required before heads/recursive proposals.
    bool kv_only{false};
    /// Draft through the small head (the output() prefix plus the
    /// session's draft table) when the model has one.
    bool draft_subset{false};
  };
  struct MtpHeadItem {
    Session* session;
    MtpOutput output;
  };
  struct MtpBatchItem {
    Session* session;
    std::span<const std::int32_t> tokens;
    std::int32_t hidden_row;
    bool kv_only{false};
  };
  /// Copies output() rows `ids` into the session's draft table from slot
  /// `first` on. Enqueued on stream(); never during graph capture.
  [[nodiscard]] bool AppendDraftRows(Session& session, std::uint32_t first,
                                     std::span<const std::int32_t> ids,
                                     std::string* error_msg) const;
  /// Empties the session's draft table from slot `first` on.
  [[nodiscard]] bool ClearDraftRows(Session& session, std::uint32_t first,
                                    std::string* error_msg) const;
  /// Runs independent short predictor chains with shared projections and
  /// private attention caches, positions and carried hidden states.
  [[nodiscard]] bool MtpForwardBatch(std::span<const MtpBatchItem> items,
                                     std::string* error_msg) const;
  /// Projects each session's carried draft hidden state with shared weights.
  [[nodiscard]] bool MtpHeads(std::span<const MtpHeadItem> items,
                              std::string* error_msg) const;
  [[nodiscard]] bool MtpForward(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::int32_t hidden_row, MtpOutput output,
                                std::string* error_msg,
                                const float* hidden_source = nullptr) const;
  /// Leading kept trunk rows, for independent predictor qualification.
  [[nodiscard]] bool CopyTrunkHidden(const Session& session,
                                     std::span<float> hidden,
                                     std::string* error_msg) const;

  /// Greedy verification keeps full logit rows on the GPU, including penalties.
  [[nodiscard]] bool GreedyMtpPredictions(
      std::span<ArgmaxCandidate> predictions,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;
  [[nodiscard]] static bool CanCompactMtpVerification(
      const sampling::SamplerState& sampler);
  /// Candidate spans remain valid until this executor next verifies a
  /// request. One transfer serves all rows; no full CPU rows are reconstructed.
  [[nodiscard]] bool SampledMtpCandidates(
      std::span<std::span<const sampling::LogitCandidate>> rows,
      const sampling::SamplerState& sampler,
      std::span<const std::int32_t> drafts, std::string* error_msg) const;

  /// A session's complete context as one host byte payload: recurrent and
  /// PLE state, KV and indexer caches up to the position, and the draft
  /// block's caches plus the `hidden_rows` most recent kept trunk rows.
  /// The payload restores into any session of this executor whose context
  /// holds the position; the pending speculative batch must be empty.
  struct SnapshotInfo {
    std::uint32_t position{0};
    std::uint32_t hidden_rows{0};
  };
  [[nodiscard]] std::uint64_t SnapshotBytes(const Session& session,
                                            std::uint32_t hidden_rows) const;
  [[nodiscard]] std::uint64_t PrefillCheckpointBytes(
      const Session& session, std::uint32_t position) const;
  [[nodiscard]] bool SaveSnapshot(
      const Session& session, std::uint32_t hidden_rows,
      std::span<std::uint8_t> payload, std::string* error_msg,
      std::shared_ptr<SnapshotState>* deferred = nullptr,
      std::shared_ptr<void> storage = {}) const;
  /// Reuse at most the rollback rows needed by the restored operation;
  /// restoration never grows scratch. Callers derive this bound from the
  /// restored policy (or the concrete verifier width in a diagnostic).
  [[nodiscard]] bool RestoreSnapshot(
      Session& session, std::span<const std::uint8_t> payload,
      SnapshotInfo* info, std::string* error_msg, std::uint32_t next_drafts = 0,
      const SnapshotState* deferred = nullptr) const;

  /// Rewinds the draft block's own context.
  void MtpRewind(Session& session, std::uint32_t position) const {
    if (back_ != nullptr) {
      back_->MtpRewind(*session.back_, position);
      return;
    }
    if (session.continuation_hooks_ && position < session.mtp_.position)
      session.continuation_hooks_->BeforeWrite(
          true, position, session.mtp_.position,
          std::min(session.mtp_.blocks, position / config().compress_ratio),
          session.mtp_.blocks);
    if (session.mtp_.position != position)
      session.mtp_.residual_valid = false;
    session.mtp_.position = position;
    session.mtp_.blocks =
        std::min(session.mtp_.blocks, position / config().compress_ratio);
  }
  [[nodiscard]] std::uint32_t MtpPosition(
      const Session& session) const noexcept {
    return session.back_ ? session.back_->mtp_.position : session.mtp_.position;
  }

  [[nodiscard]] const Config& config() const noexcept {
    return model_->config();
  }
  [[nodiscard]] std::uint32_t max_batch() const noexcept {
    return back_ != nullptr ? std::max(options_.max_batch, pipeline_rows_)
                            : options_.max_batch;
  }
  [[nodiscard]] std::uint32_t max_speculative() const noexcept {
    return options_.max_speculative;
  }
  [[nodiscard]] bool has_mtp() const noexcept {
    return back_ != nullptr ? back_->has_mtp() : model_->has_mtp();
  }

private:
  friend class Session;
  /// Layer split (see SetBack). `back_` is set on the front executor; the
  /// back executor's own role follows from its model's DeviceSlice.
  std::unique_ptr<Executor> back_owner_;
  Executor* back_{nullptr};
  /// Pinned residual rows the front's last layer writes and the back's first
  /// layer reads ([max_batch][hc_dim] floats). Allocated by the back.
  mutable float* res_in_host_{nullptr};
  /// Residual buffers: [0] and [1] alternate between the passes of a prefill,
  /// [2] serves decode graphs (a decode inside a prefill's layer hook must
  /// not touch the prefill's).
  float* split_res_[3]{nullptr, nullptr, nullptr};
  mutable float* res_out_prefill_{nullptr};
  /// A second back executor, on the same device and weights, for prefill
  /// passes: prefill runs on a worker thread while decode (through the layer
  /// hook) uses back_. 0 for every executor but that one.
  std::unique_ptr<Executor> back_prefill_owner_;
  Executor* back_prefill_{nullptr};
  std::uint32_t executor_id_{0};
  [[nodiscard]] Executor* PrefillBack() const noexcept {
    return back_prefill_ != nullptr ? back_prefill_ : back_;
  }
  /// This executor may run `s` (same model; the session's state is plain
  /// device memory, its graphs are keyed by executor).
  [[nodiscard]] bool Shares(const Session& s) const noexcept {
    return s.owner_ == this ||
           (s.owner_ != nullptr && s.owner_->model_ == model_);
  }
  std::uint32_t pipeline_rows_{0};
  bool ForwardPipelined(Session& session, std::span<const std::int32_t> tokens,
                        std::uint32_t n_logits, float* logits,
                        std::string* error_msg,
                        std::span<const std::int32_t> next) const;
  mutable float* res_out_host_{nullptr};
  [[nodiscard]] std::uint32_t layer_begin() const noexcept {
    return std::min(model_->slice().first, config().num_layers);
  }
  [[nodiscard]] std::uint32_t layer_end() const noexcept {
    return std::min(model_->slice().end, config().num_layers);
  }
  /// Whether this executor runs the PLE layer (and so reads the n-gram rows).
  [[nodiscard]] bool OwnsPle() const noexcept {
    return config().ple_layer < 0 ||
           (static_cast<std::uint32_t>(config().ple_layer) >= layer_begin() &&
            static_cast<std::uint32_t>(config().ple_layer) < layer_end());
  }
  [[nodiscard]] int device() const noexcept { return model_->slice().device; }
  /// Layers this executor runs that carry recurrent state.
  [[nodiscard]] std::uint32_t OwnedLinearLayers() const noexcept {
    std::uint32_t count = 0;
    for (std::uint32_t il = layer_begin(); il < layer_end(); ++il)
      count += config().IsLinearLayer(il) ? 1U : 0U;
    return count;
  }
  bool RollbackStage(Session& session, std::uint32_t keep,
                     std::string* error_msg, float* logits) const;
  bool ForwardStage(Session& session, std::span<const std::int32_t> tokens,
                    std::uint32_t n_logits, float* logits, ForwardMode mode,
                    std::string* error_msg,
                    std::span<PrefillCheckpoint* const> checkpoints,
                    std::span<const std::int32_t> next) const;
  /// NPU offload buffers (ported from the fork): one A buffer per 4096-token
  /// group of a chunk and kNpuSlicesMax C buffers per group.
  std::vector<int> npu_a_;
  std::vector<int> npu_a_lo_;  ///< residual-pass activations (shared expert)
  std::vector<int> npu_c_;
  friend struct ExecutorTestAccess;  // capture failure injection in GPU tests
  Executor() = default;

  /// Visits every device region of a snapshot in payload order with
  /// (device pointer or null when sizing, payload offset, bytes, name).
  /// Returns the payload size, or 0 once a visit failed.
  template<typename Visit>
  static std::uint64_t WalkSnapshot(const SnapshotHeader& h,
                                    const Session* session, Visit&& visit);

  /// An activation batch quantized once for the decode GEMVs; `data` is
  /// null when the batch is wide enough for the tiled path.
  struct Q8Input {
    const float* x;
    const void* data;
    std::uint32_t n;
    std::uint32_t k;
  };
  bool Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                Q8Input* q, std::string* error_msg) const;
  /// Q8_1 rows of a small-batch input that its producer kernel already
  /// wrote (byte-identical to Quantize's), or null.
  const void* ReadyQ8(const float* x, std::uint32_t n_tokens,
                      std::uint32_t k) const;
  /// Forgets the producer-written Q8_1 rows (their sources are rewritten).
  void DropReadyQ8() const;
  bool Dense(const DeviceTensor& w, const Q8Input& q, float* out,
             std::string* error_msg) const;
  bool Dense(const DeviceTensor& w, const float* x, float* out,
             std::uint32_t n_tokens, std::string* error_msg) const;
  /// out = (up . x) * silu(gate . x); s_.shexp_gate is scratch.
  /// With `down` (the projection that consumes the result), a wide batch
  /// leaves only that projection's staged input form (F16 rows in
  /// s_.x_half or the tiled Q8 layout in s_.x_q8t, registered in the input
  /// cache); `out` then holds the gate projection, not the result.
  bool GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                  const float* x, float* out, std::uint32_t n_tokens,
                  const DeviceTensor* down, std::string* error_msg) const;
  /// Reuse or populate the F16 activation staging buffer.
  void PrepareHalfInput(const float* x, std::uint32_t rows,
                        std::uint32_t cols) const;
  /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
  bool DenseF16Route(const DeviceTensor& w, std::uint32_t n_tokens) const;
  void RoutedHints(const DeviceTensor& w, std::uint32_t n_tokens) const;
  /// Reads the routing of the current batch back and derives the tile
  /// hints for its expert GEMMs (tiled batches only).
  bool RouteHints(std::uint32_t n_tokens, std::string* error_msg) const;
  /// Routed gate/up projections followed by SwiGLU.
  bool GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                    const float* x, const std::int32_t* ids, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    std::string* error_msg) const;
  bool Experts(const DeviceTensor& w, const float* x, const std::int32_t* ids,
               float* out, std::uint32_t n_rows, std::uint32_t n_used,
               std::uint32_t n_tokens, std::string* error_msg) const;
  /// `normed` says the previous Combine already produced m's grouped norm
  /// of res (F32 in s_.xn, or F16 plus tiled Q8 on the wide route).
  /// `half_only` leaves only the F16 copy of `mixed`; `no_f32` keeps its
  /// F16 and tiled Q8 copies but skips the F32 rows nothing reads.
  bool HcMix(const DeviceMixer& m, const float* res, bool normed, float* mixed,
             float* inject, std::uint32_t n_tokens, std::string* error_msg,
             bool half_only = false, bool no_f32 = false) const;
  /// Share mixer projections across decode requests without selecting the
  /// prefill arithmetic. Injection rows are compact across the whole batch.
  bool HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                  float* mixed, float* inject, std::uint32_t rows,
                  std::string* error) const;
  void CombineBatch(float* res, const float* gamma, std::uint32_t rows) const;
  /// Residual update by the block output plus the grouped norm for the next
  /// mixer (`gamma`); wide batches write it as F16 and tiled Q8. With that
  /// mixer's F32 `inject_w`, the fused MoE combine also leaves its inject
  /// partials in s_.inject (inject_fused_). A decode combine whose `next`
  /// mixer HcMix runs immediately after, with nothing reading res or xn in
  /// between, is left to that mixer's single launch (FusedMixer).
  void Combine(float* res, const float* gamma, std::uint32_t n_tokens,
               const float* inject_w = nullptr,
               const DeviceMixer* next = nullptr) const;
  /// Whether HcMix runs a decode batch of `m` as one HcMixQ8Fused launch.
  bool FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const;
  /// Hashes the batch's n-gram rows and starts reading them from disk, so
  /// the read overlaps the layers before the PLE one.
  bool PleFetch(Session& s, std::span<const std::int32_t> tokens,
                bool speculative, std::string* error_msg) const;
  bool WaitPle(std::string* error_msg) const;
  /// Starts reading `next`'s rows into the prefetch buffer. Best effort: a
  /// prefetch that cannot start is skipped.
  void PrefetchPle(const Session& s, std::span<const std::int32_t> next) const;
  /// Waits for a prefetch in flight before another read; its rows stay
  /// claimable.
  void FinishPrefetch() const;
  bool Ple(const DeviceLayer& l, Session& s, std::uint32_t n_tokens, float* res,
           bool speculative, std::string* error_msg,
           bool embeddings_ready = false,
           std::span<PrefillCheckpoint* const> checkpoints = {}) const;
  bool LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                       const float* x, float* out, std::uint32_t n_tokens,
                       bool speculative, std::string* error_msg,
                       bool projections_ready = false,
                       bool project_output = true,
                       GdnCheckpoint checkpoint = {}) const;
  /// `pos`/`first_block` are device values; `start_pos` and `pool_grid`
  /// are their host-side counterparts for the eager-only decisions.
  bool Attention(const DeviceLayer& l, Session::AttentionState& s,
                 const float* x, float* out, std::uint32_t n_tokens,
                 const std::uint32_t* pos, const std::uint32_t* first_block,
                 std::uint32_t start_pos, std::uint32_t pool_grid,
                 std::uint32_t max_context, bool sparse, std::string* error_msg,
                 bool last_only = false, bool projections_ready = false,
                 bool project_output = true,
                 PassCheckpoints checkpoints = {}) const;
  /// Orders the main stream after the work queued on side_stream_.
  bool JoinSide(std::string* error_msg) const;
  bool Moe(const DeviceLayer& l, const float* x, float* out,
           std::uint32_t n_tokens, std::string* error_msg,
           bool last_only = false) const;
  /// Whether MoeExperts takes the routed F16 WMMA route, whose epilogue the
  /// following combine absorbs (see Moe).
  bool WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const;
  /// Runs routed experts after the router and shared expert are ready.
  bool MoeExperts(const DeviceLayer& l, const float* x, float* out,
                  std::uint32_t n_tokens, std::string* error_msg) const;
  bool MoeBatch(const DeviceLayer& l, const float* x, float* out,
                std::uint32_t rows, std::string* error) const;
  /// Whether a draft of `session` requesting the small head gets it.
  bool UseDraftSubset(const Session& session, bool requested) const noexcept {
    return requested && !model_->draft_output().empty() &&
           session.mtp_.draft_rows != nullptr;
  }
  /// The session's draft table as a weight of speculative::kDraftVocabExtraRows
  /// rows.
  DeviceTensor DraftTable(const Session& session) const noexcept;
  /// Small-head draft logits: prefix rows, then the table rows with empty
  /// slots at -infinity.
  bool DraftLogits(const Session& session, const float* x, float* logits,
                   std::string* error_msg) const;
  /// Selects the greedy token or compact candidates from MTP draft logits.
  /// With `draft`, the logits come from that session's small head and the
  /// returned IDs are remapped to token IDs.
  bool MtpHead(const DeviceMixer& head, const float* res, bool token,
               bool candidates, const Session* draft,
               std::string* error_msg) const;
  /// Enqueues one trunk batch (control and token upload through logits).
  bool ForwardBody(Session& session, std::uint32_t n, std::uint32_t n_logits,
                   bool download_logits, bool speculative, bool sparse,
                   std::uint32_t start_pos, std::uint32_t pool_grid,
                   std::uint32_t first_layer, std::uint32_t end_layer,
                   std::string* error_msg,
                   std::span<PrefillCheckpoint* const> checkpoints = {},
                   bool embeddings_ready = false) const;
  bool MtpBody(Session& session, std::uint32_t n, std::uint32_t pos, bool token,
               bool candidates, std::string* error_msg, std::uint32_t pool_grid,
               const float* hidden_source, MtpTrace* trace, bool kv_only,
               bool draft_subset) const;
  /// Runs `body` eagerly, or as the session's captured graph for `key`
  /// when `graph` is set. A prefix may leave its work queued so the host
  /// can wait for disk reads while the GPU computes it.
  /// The layer index when the expert helper takes part of this prefill
  /// layer's experts (wide route), else -1.
  [[nodiscard]] int HelperWideLayer(const DeviceLayer& l, std::uint32_t rows,
                                    bool last_only) const;
  bool Run(Session& session, std::uint64_t key, bool graph,
           const std::function<bool()>& body, std::string* error_msg,
           bool synchronize = true) const;
  bool RunImpl(Session& session, std::uint64_t key, bool graph,
               const std::function<bool()>& body, std::string* error_msg,
               bool synchronize) const;
  /// The host-side dispatch state a pass advances. A pass that is executed
  /// and then recorded again must restore it first (Run).
  [[nodiscard]] auto DispatchState() const {
    return std::tie(moe_pending_, defer_residual_, res_deferred_,
                    shexp_half_ready_, q8t_src_, q8t_rows_, q8t_cols_,
                    half_src_, half_rows_, half_cols_, half_bf16_, xn_half_,
                    inject_parts_, inject_fused_, q8_slot_, xn_q8_ready_,
                    mixed_q8_ready_, pending_combine_);
  }
  /// A copy of the DispatchState values, to assign back to it.
  [[nodiscard]] auto SavedDispatch() const {
    return std::apply(
        [](const auto&... fields) { return std::make_tuple(fields...); },
        DispatchState());
  }
  /// Times every layer's one-row MoE with and without the shared-expert
  /// overlap and keeps the faster layout in decode_overlap_. Create calls it
  /// once, after allocating scratch (about 120 ms). Touches only scratch and
  /// restores DispatchState: no session or model state.
  bool CalibrateDecodeOverlap(std::string* error_msg);

  const DeviceModel* model_{nullptr};
  NgramTable* ngram_{nullptr};
  Options options_;
  [[nodiscard]] std::shared_ptr<SnapshotAllocator> GetSnapshotAllocator() const;
  mutable std::once_flag snapshot_allocator_once_;
  mutable std::shared_ptr<SnapshotAllocator> snapshot_allocator_;
  /// One region per in-pass checkpoint slot, allocated on first use.
  mutable std::shared_ptr<void> checkpoint_storage_[kMaxPassCheckpoints];
  /// The bytes of one checkpoint slot for `session`.
  [[nodiscard]] std::size_t CheckpointSlotBytes(const Session& session) const;
  /// The stream kernels are queued on. Overlapped work swaps in side_stream_
  /// for its launches and joins back through side_done_ (JoinSide).
  mutable hipStream_t stream_{nullptr};
  hipStream_t side_stream_{nullptr};
  hipEvent_t side_start_{nullptr};
  hipEvent_t side_done_{nullptr};
  mutable bool side_pending_{false};  ///< side_done_ not yet waited on
  /// Whether 1-8-row decode passes run the shared expert on side_stream_.
  /// Their graphs then fork and join once per MoE layer, and what those two
  /// cross-stream dependencies cost depends on the runtime. On Linux/ROCm
  /// 10.1 they are cheap and the overlap speeds decode up about 1.5%. On
  /// Windows/TheRock 10.0 they cost about 50 us per layer, more than the
  /// whole shared expert takes (issue #1107). Create measures both layouts
  /// (CalibrateDecodeOverlap). Wide and prefill passes always overlap.
  bool decode_overlap_{false};
  /// True only while Run records a graph. Overlapped launches check capture
  /// membership at the fork; eager/replay tests separately check the results.
  /// False on replay, which executes no host dispatch or membership queries.
  mutable bool capturing_{false};
  hipEvent_t counts_ready_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<BlasLt> blaslt_;

  // Scratch, sized for max_batch tokens. Names follow reference.cpp.
  struct Scratch {
    std::int32_t* tokens;
    void* x_half;   ///< activations narrowed to the weight's 16-bit type
    void* x_q8[2];  ///< Q8_1 activations of a decode batch, alternating
    /// Q8_1 rows of a decode batch written by the kernel that produces
    /// them: xn by HcCombine, lo by SiluScale, mixed by the mix epilogue.
    void* xn_q8_1;
    void* lo_q8_1;
    void* mixed_q8_1;
    void* gdn_q8_1;  ///< by the GDN epilogue (ssm_out's input)
    void* ctx_q8_1;  ///< by the attention output gate (attn_out's input)
    void* x_q8t;     ///< tiled Q8 activations of a wide batch (W8A8 route)
    float* res;
    float* xn;
    __half* xn_half;  ///< xn as F16 on the F16 mixer input route
    void* xn_q8t;     ///< xn as tiled Q8 for the W8A8 mixer down projection
    float* lo;
    float* hc_gate;
    float* mixed;
    float* inject;
    float* block_out;
    float* hc_defer_w;  ///< [t][4] stream weights of a deferred combine
    // linear attention
    float* qkv;
    float* z;
    float* qkvz;  ///< [t][qkv | z] from the stacked projection
    float* alpha_beta;
    float* conv_scratch;
    float* qn;
    float* kn;
    float* gdn_raw;
    float* gdn_out;
    // attention
    float* qg;  ///< [t][q|gate (; k ; v)]
    float* q;
    float* attn_gate;
    float* k;
    float* v;
    float* iq;
    float* ik;
    std::uint32_t* mask;
    float* scores;
    float* ctx;
    float* attn_partials;        ///< split-key partials of a narrow batch
    std::uint32_t* attn_lists;   ///< [row][selection budget] compacted blocks
    std::uint32_t* attn_counts;  ///< selected blocks per narrow-batch row
    // ple
    float* ple_emb;
    float* ple_key;
    float* ple_value;
    float* ple_query;
    float* ple_gated;
    float* ple_norm;
    float* ple_conv;
    float* ple_history_scratch;
    // moe
    float* router;
    std::int32_t* ids;
    std::int32_t* ids_cold;  ///< ids without the expert helper's experts
    std::uint32_t* expert_counts;
    // Routed WMMA route: 16-row padded bucket bounds, scatter cursors, the
    // compact row -> (token, slot) maps and the tiled Q8 gathered rows.
    std::int32_t* routed_bounds;
    std::int32_t* routed_cursors;
    std::int32_t* rows_token;
    std::int32_t* rows_slot;
    std::int32_t* routed_tiles;  ///< (expert | tile << 16) per launched tile
    float* weights;
    float* gate_e;
    float* up_e;
    float* down_e;
    float* shexp_gate;
    float* shexp_up;
    float* shexp_out;
    /// Shared-expert SwiGLU rows narrowed for the F16 down projection, so
    /// s_.x_half keeps the routed experts' token rows.
    __half* shexp_half;
    // head and hidden rows kept for the draft block
    float* logits;
    // mtp
    float* mtp_h;
    float* mtp_embd;
    float* mtp_eproj;
    float* mtp_res;
    ArgmaxCandidate* mtp_argmax;
    std::int32_t* mtp_token;
    /// Expert IDs (all zero) of the Q4_K draft head's rows.
    std::int32_t* draft_head_ids;
    std::uint32_t* mtp_ids;
    std::uint32_t* mtp_scratch_ids;
    float* mtp_scores;
  };
  mutable Scratch s_{};
  [[nodiscard]] Scratch RowScratch(const Scratch& base,
                                   std::uint32_t offset) const;
  void UseScratch(const Scratch& scratch) const;
  bool DenseBatch(const DeviceTensor& w, const float* x, float* out,
                  std::uint32_t rows, std::string* error_msg) const;
  bool GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                       const float* x, float* out, std::uint32_t rows,
                       std::string* error) const;
  bool QuantizeBatch(const float* x, std::uint32_t rows, std::uint32_t cols,
                     std::string* error) const;
  bool AllocateBatch(std::string* error_msg) const;
  /// Shared transient storage, grown only for penalty-aware verification.
  mutable sampling::TokenPenalty* verification_penalties_{nullptr};
  mutable std::size_t verification_penalty_capacity_{0};
  static constexpr std::size_t kCompactPenaltyLimit = 4096;
  std::uint32_t* verification_ids_{nullptr};
  std::uint32_t* verification_scratch_ids_{nullptr};
  sampling::LogitCandidate* verification_candidates_{nullptr};
  sampling::LogitCandidate* verification_candidates_host_{nullptr};
  mutable std::vector<sampling::TokenPenalty> verification_penalty_host_;
  /// Allocated only when concurrent decoding is first requested.
  mutable float* batch_logits_{nullptr};
  mutable Session::Control* batch_controls_{nullptr};
  mutable MtpCandidateLogits* batch_candidates_host_{nullptr};
  // Mapped descriptors, one slice per layer: GPU reads cannot race the host
  // preparing the next layer. ForwardBatch drains before reusing this table.
  mutable GdnBatchItem* batch_gdn_host_{nullptr};
  mutable GdnBatchItem* batch_gdn_{nullptr};
  mutable std::uint32_t batch_rows_{0};
  /// Rollback rows of a wide verification's later segments. Only one wide
  /// pass is pending at a time (Forward/Rollback of the session decoding
  /// alone), so the executor owns them. Segment s >= 1 keeps the state at
  /// its start (restored when every row before it is kept) and its own
  /// snapshot rows.
  struct WideSegment {
    std::vector<RollbackRows> conv;   ///< per layer, linear layers only
    std::vector<RollbackRows> state;  ///< per layer, linear layers only
    std::vector<float*> conv_start;   ///< per layer
    std::vector<float*> state_start;  ///< per layer
    RollbackRows ple;
    float* ple_start{nullptr};
  };
  mutable std::vector<WideSegment> wide_segments_;
  mutable std::vector<float*> wide_allocations_;
  mutable Session::Control* wide_controls_{nullptr};
  /// Rows of the pending wide verification, or 0.
  mutable std::uint32_t wide_rows_{0};
  std::uint32_t copy_rows_cap_{kWideRows};
  /// Compact sampled candidates of a wide verification's rows.
  mutable std::vector<std::vector<sampling::LogitCandidate>> wide_candidates_;
  bool EnsureWideSegments(std::uint32_t segments, std::string* error) const;
  [[nodiscard]] std::size_t WideSegmentFloats() const;
  bool ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                        std::string* error) const;
  bool ForwardBatchStage(std::span<const BatchItem> items, bool wide,
                         std::string* error) const;
  mutable const float* selected_logits_{nullptr};
  [[nodiscard]] const float* VerificationLogits() const {
    return selected_logits_ != nullptr ? selected_logits_ : s_.logits;
  }
  std::uint32_t mask_words_{0};
  /// Session capacity the sparse-mask rows and score scratch are sized for:
  /// max(native context, Options::max_context).
  std::uint32_t context_capacity_{0};
  /// YaRN constants every rope launch receives (disabled: original path).
  /// With dynamic YaRN they are the running session's (UseYarn).
  mutable YarnRope yarn_{};
  /// Dynamic YaRN: point the rope launches at `s`'s constants before a
  /// per-session forward, so sessions at different factors never share them.
  void UseYarn(const Session& s) const noexcept {
    if (dynamic_yarn_)
      yarn_ = s.yarn_rope_;
  }
  bool dynamic_yarn_{false};
  RopeScaling yarn_max_{};  ///< configured static scaling (dynamic ceiling)
  /// Bounded score scratch, shared by sequential selector chunks.
  std::size_t select_score_floats_{0};
  std::vector<void*> allocations_;
  /// Coherent pinned storage, read directly by the GPU through s_.ple_emb.
  /// Reused only after the preceding forward has drained its stream.
  mutable hip::HostAllocations host_allocations_;
  float* host_emb_{nullptr};
  mutable std::vector<std::uint32_t> host_rows_;
  mutable std::vector<NgramGatherOwner> ngram_owners_;
  mutable bool ple_pending_{false};
  /// The rows a prefill chunk reads are a pure function of its tokens and
  /// the n-gram history before them, so prefetched rows are claimed only by
  /// a batch with that history whose tokens extend, or are extended by, the
  /// prefetched ones, whichever session it belongs to. A claim copies them
  /// into host_emb_, whose stable address is retained by captured graphs.
  struct PlePrefetch {
    bool pending{false};  ///< read in flight
    bool ready{false};    ///< rows complete in `rows`
    /// Leading batch tokens whose rows WaitPle collects from `rows`.
    std::size_t claimed{0};
    /// The batch extends past `tokens`; the table reads its remaining rows.
    bool tail{false};
    NgramHistory before;
    NgramHistory after;
    std::vector<std::int32_t> tokens;
    std::vector<float> rows;
  };
  [[nodiscard]] bool AllocateScratch(std::size_t T, Scratch* out,
                                     std::string* error_msg);
  mutable PlePrefetch prefetch_;
  mutable std::span<const std::int32_t> prefetch_next_;
  // Pinned host staging the launched (or captured) work reads and writes.
  Session::Control* control_host_{nullptr};
  std::int32_t* tokens_host_{nullptr};
  std::uint32_t* counts_host_{nullptr};
  std::int32_t* tiles_host_{nullptr};           ///< routed tile map staging
  mutable std::uint32_t routed_max_rows_{0};    ///< 0 = no readback yet
  mutable std::uint32_t routed_n_tiles_{0};     ///< routed_tile_rows_ tiles
  mutable std::uint32_t routed_wide_tiles_{0};  ///< prefill 128-row tiles
  mutable std::uint32_t routed_tile_rows_{48};  ///< token rows per tile
  mutable int routed_tile_cols_{0};
  float* logits_host_{nullptr};
  std::int32_t* mtp_token_host_{nullptr};
  MtpCandidateLogits* mtp_candidates_host_{nullptr};
  /// The model geometry allows the wide mixer route (see Combine).
  bool wide_mixer_{false};
  /// Set by Moe when its epilogue is left for the combine that follows.
  /// Abliteration adapter (see abliteration.hpp): the adapted block outputs and
  /// embedding rows have one direction removed before anything reads them. An
  /// adapter turns off the deferred residual update and the deferred MoE
  /// epilogue, which would leave a block output unmaterialized.
  [[nodiscard]] bool Projecting() const noexcept {
    return model_->abliteration() != nullptr;
  }
  void ProjectMixerOutput(std::uint32_t layer, float* y,
                          std::uint32_t rows) const;
  void ProjectFfnOutput(std::uint32_t layer, float* y,
                        std::uint32_t rows) const;
  void ProjectEmbeddings(float* res, std::uint32_t tokens) const;
  void ProjectPleValue(float* y, std::uint32_t rows) const;
  mutable bool moe_pending_{false};
  /// Expert split: the device that computes the hot experts, and the pass in
  /// flight (rows and layers [lo, hi) it serves; rows 0 = none).
  std::unique_ptr<ExpertHelper> helper_;
  struct HelperPass {
    std::uint32_t rows{0};
    std::uint32_t lo{0};
    std::uint32_t hi{0};
    bool wide{false};  ///< a prefill pass: the helper's wide route
  };
  mutable HelperPass helper_pass_;
  /// Layer whose request Moe has posted and MoeExperts has yet to collect.
  mutable int helper_layer_{-1};
  /// The posted layer takes the wide (prefill) route.
  mutable bool helper_layer_wide_{false};
  /// GUFO_PREFILL_PROFILE=1: stream events around each wide layer's MoE.
  mutable std::vector<hipEvent_t> prof_events_;
  mutable unsigned prof_layers_{0};
  void ProfMark(int which, std::uint32_t rows) const;
  void ProfReport(std::uint32_t rows) const;
  /// Requests posted to the helper in the pass in flight.
  mutable std::uint32_t helper_posts_{0};
  /// Set before an attention-side combine whose FFN combine fuses the MoE
  /// epilogue: that combine may then leave its residual update to the next
  /// one (res_deferred_), which reads s_.block_out and s_.hc_defer_w.
  mutable bool defer_residual_{false};
  mutable bool res_deferred_{false};
  /// Set by GatedDense when s_.shexp_half holds the SwiGLU rows its F16
  /// down projection reads.
  mutable bool shexp_half_ready_{false};
  // What s_.x_q8t / s_.x_half currently hold (input pointer, rows, cols,
  // and the half type), so a projection over the same rows skips its
  // activation pass. Cleared whenever the source buffer is rewritten.
  mutable const float* q8t_src_{nullptr};
  mutable std::uint32_t q8t_rows_{0};
  mutable std::size_t q8t_cols_{0};
  mutable const float* half_src_{nullptr};
  mutable std::uint32_t half_rows_{0};
  mutable std::size_t half_cols_{0};
  mutable bool half_bf16_{false};
  /// Set by a combine that wrote s_.xn_half / s_.xn_q8t instead of s_.xn.
  mutable bool xn_half_{false};
  /// Partial sums per inject logit the last HcMix left in s_.inject.
  mutable std::uint32_t inject_parts_{1};
  /// Inject weights whose partials the last combine already wrote to
  /// s_.inject, so the following HcMix skips its inject pass.
  mutable const float* inject_fused_{nullptr};
  mutable unsigned q8_slot_{0};
  /// Producer-written Q8_1 rows (see ReadyQ8): source, rows and width.
  struct ReadyRows {
    const float* src{nullptr};
    const void* data{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
  };
  mutable ReadyRows xn_q8_ready_;
  mutable ReadyRows mixed_q8_ready_;
  /// A decode combine left to the next mixer's one-launch HcMixQ8Fused
  /// (see Combine): HcCombineQ8_1's operands when Combine ran.
  struct PendingCombine {
    const DeviceMixer* mixer{nullptr};
    float* res{nullptr};
    const float* gamma{nullptr};
    const float* block_out{nullptr};
    const float* inject{nullptr};
    std::uint32_t inject_parts{1};
    float* xn{nullptr};
    void* xn_q8{nullptr};
    std::uint32_t n{0};
  };
  mutable PendingCombine pending_combine_;
  mutable std::vector<std::uint32_t> hook_layers_;
  mutable std::function<void()> hook_;
  mutable void* hook_park_{nullptr};  ///< parked rows; allocated on first use
  /// This pass reads its n-gram rows at its start rather than from a
  /// previous pass's prefetch.
  mutable bool ple_cold_{false};
  /// The next chunk's n-gram prefetch waits for this pass's first yield.
  mutable bool prefetch_deferred_{false};
  bool RunLayerHook(Session& session, std::string* error_msg) const;
  void* hc_fused_state_{nullptr};  ///< HcMixQ8Fused's counters (zeroed)

  // ---- Two-bank NPU prefill (ported from the fork) ----
  /// An NPU projection submitted ahead of its layer (see PrepareNpuLayer).
  struct PreparedNpu {
    bool valid{false};
    bool linear{false};
    std::uint32_t layer{0};
    std::uint32_t groups{0};
    std::uint32_t slices{0};
    const int* c_ids{nullptr};
    const std::uint8_t* const* table{nullptr};  ///< device table of C streams
    std::uint64_t ticket{0};
  };
  /// Everything one bank leaves behind between layers that the next layer of
  /// the same bank reads (the other bank's layers run in between).
  struct BankCache {
    bool moe_pending{false};
    bool defer_residual{false};
    bool res_deferred{false};
    bool shexp_half_ready{false};
    const float* q8t_src{nullptr};
    std::uint32_t q8t_rows{0};
    std::size_t q8t_cols{0};
    const float* half_src{nullptr};
    std::uint32_t half_rows{0};
    std::size_t half_cols{0};
    bool half_bf16{false};
    bool xn_half{false};
    std::uint32_t inject_parts{1};
    const float* inject_fused{nullptr};
    unsigned q8_slot{0};
    ReadyRows xn_q8_ready;
    ReadyRows mixed_q8_ready;
  };
  void SaveCache(BankCache* cache) const;
  void LoadCache(const BankCache& cache) const;
  void SetScratchHost(const Scratch& scratch, Session::Control* control,
                      std::int32_t* tokens);
  [[nodiscard]] bool EnsureBankBScratch(std::string* error_msg);
  /// Waits for a prepared NPU projection and decodes it into the layer's
  /// projection buffer, so the layer skips its own projection.
  [[nodiscard]] bool FinishPreparedNpu(const DeviceLayer& l, std::uint32_t n,
                                       std::string* error_msg) const;
  mutable PreparedNpu prepared_npu_;
  mutable bool npu_ssm_ready_{false};
  mutable bool npu_qkv_ready_{false};
  /// C-stream table and group size of the prepared linear projection.
  mutable const std::uint8_t* const* npu_table_{nullptr};
  mutable const int* npu_c_ids_{nullptr};
  mutable std::uint32_t npu_group_tokens_{0};
  struct RetryBackup {
    float* buffer{nullptr};
    std::size_t floats{0};
    const Session* owner{nullptr};  ///< session the backup was taken from
    NgramHistory ngram;
    bool unavailable{false};  ///< the buffer could not be set up: retry is off
  };
  mutable RetryBackup retry_;
  std::array<const std::uint8_t**, 2> npu_whole_table_{};
  Scratch bank_b_scratch_{};
  bool bank_b_allocated_{false};
  Session::Control* bank_b_control_host_{nullptr};
  std::int32_t* bank_b_tokens_host_{nullptr};
  std::array<std::vector<int>, 2> npu_whole_a_{};
  std::array<std::vector<int>, 2> npu_whole_c_{};
  std::uint32_t npu_whole_groups_{0};
  bool npu_whole_enabled_{false};
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_EXECUTOR_HPP_
