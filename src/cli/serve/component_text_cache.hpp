#ifndef GUFO_SERVER_COMPONENT_TEXT_CACHE_HPP_
#define GUFO_SERVER_COMPONENT_TEXT_CACHE_HPP_

#include <chrono>
#include <functional>
#include <memory>
#include <optional>

#include "gufo/ext/text.hpp"
#include "src/cache/checkpoint.hpp"
#include "src/cache/component_resources.hpp"
#include "src/cache/streaming.hpp"
#include "src/cli/serve/component_cache_metrics.hpp"
#include "src/cli/serve/continuation_types.hpp"
#include "src/cli/serve/text_publication_wait.hpp"

namespace gufo::server {
using ext::TextModelRunner;
using ext::TextPromptContext;
using ext::TextRunnerDiskCacheOptions;
using ext::TextRunnerState;

// The capture/backing contracts are cache-owned (RFC step 6); these aliases
// keep the serving spelling.
using cache::ComponentCacheResources;
using cache::ComponentCaptureBuffer;

// Model-independent serving orchestration; the model supplies physical storage
// and binds its ordinary execution facade to adapter-owned slots.
class ComponentTextCache {
public:
  struct Impl;
  class Lease {
  public:
    struct Impl;
    explicit Lease(std::unique_ptr<Impl>);
    ~Lease();
    Lease(const Lease&) = delete;
    [[nodiscard]] ContinuationState& state() const;
    [[nodiscard]] bool cache_hit() const noexcept;
    [[nodiscard]] std::size_t cached_tokens() const noexcept;
    [[nodiscard]] std::size_t restored_snapshot_bytes() const noexcept;
    [[nodiscard]] double restore_ms() const noexcept;
    [[nodiscard]] bool restored_from_disk() const noexcept;
    [[nodiscard]] ContinuationLookup lookup() const noexcept;
    [[nodiscard]] bool HasSnapshotFor(std::span<const ContinuationToken>) const;
    [[nodiscard]] bool TryReserveSnapshot(
        std::size_t, std::size_t, bool = false,
        SnapshotPurpose = SnapshotPurpose::kContinuation,
        std::span<const ContinuationToken> = {});
    void SkipSnapshot(SnapshotEventReason, std::size_t, std::size_t) noexcept;
    /// Publishing this lease's next durable capture is not skipped because a
    /// nearby checkpoint is already queued (used when the capture is the only
    /// copy of a frontier that is about to be released).
    void RequireDurable() noexcept;
    std::size_t PublishSnapshot(std::vector<ContinuationToken>,
                                std::shared_ptr<const ContinuationSnapshot>,
                                bool = false);
    std::size_t Commit(std::vector<ContinuationToken>,
                       std::shared_ptr<const ContinuationSnapshot> = {},
                       std::vector<ContinuationToken> = {});
    void Invalidate() noexcept;
    [[nodiscard]] std::size_t CaptureBytes() const;
    [[nodiscard]] std::size_t CaptureBytes(std::size_t boundary) const;
    [[nodiscard]] std::unique_ptr<ContinuationSnapshot> Capture();
    void PreparePrefill(std::size_t tokens);
    [[nodiscard]] ComponentCacheMetrics Metrics() const;
    [[nodiscard]] std::vector<std::size_t> PlannedCaptures(
        std::size_t stable) const;

  private:
    friend class ComponentTextCache;
    std::unique_ptr<Impl> impl_;
  };
  // Ledger room for index and request metadata when the RAM cache is off. It
  // caps accounting only; the memory is not reserved. A caller sizing the
  // ledger from host RAM keeps at least this much, so a host short of its
  // reserve still loads the model with the cache off.
  static constexpr std::size_t kOffMetadataBytes = std::size_t{64} << 20;
  // Slots allocate under the larger of ram_bytes and ceiling_bytes, so a
  // smaller budget does not refuse what they pin. The RAM limit then becomes
  // the budget plus those pins, within the host ceiling. With `ram_enabled`
  // false, ram_bytes is ignored: no checkpoint stays in RAM and no backing is
  // committed, unless a disk cache needs some to stage captures.
  ComponentTextCache(std::shared_ptr<TextModelRunner>, std::size_t,
                     std::size_t ram_bytes,
                     const std::optional<TextRunnerDiskCacheOptions>&,
                     bool automatic_ram = false, std::size_t ceiling_bytes = 0,
                     bool ram_enabled = true);
  ~ComponentTextCache();
  [[nodiscard]] std::unique_ptr<Lease> Acquire(
      std::span<const ContinuationToken>, const std::function<bool()>&,
      std::shared_ptr<const TextPromptContext>, bool, std::size_t, bool,
      bool persist = true);
  // A disk job is writing a prefix of the prompt much deeper than any
  // restorable boundary; admission may wait for it instead of prefilling.
  // A nonzero checkpoint ID follows that one job, even if another deeper job
  // is submitted later. Its current gain may shrink as usable cache improves.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const ContinuationToken> prompt,
      const TextPromptContext* context, std::uint64_t checkpoint_id = 0) const;
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const ContinuationToken>, const TextPromptContext*,
      bool common = false) const;
  // Re-tokenizing a conversation can split a previous answer differently from
  // the tokens the model sampled, and a recurrent frontier cannot rewind to
  // the first difference (#1154). When the prompt repeats the whole text of an
  // idle live frontier, replace that part with the frontier's own tokens.
  // With `trimmed` (a chat template rendered the prompt), whitespace it trimmed
  // from the edges of a reply stays as the model generated it; whitespace
  // missing anywhere else is an edit. A frontier ending inside a prompt token
  // continues with the rest of that token. `stable` follows the rewrite, and
  // the prompt stays below `max_tokens`. Returns whether the prompt changed.
  bool AlignToLiveFrontier(std::vector<ContinuationToken>& prompt,
                           std::size_t& stable, std::size_t max_tokens,
                           bool trimmed) const;
  [[nodiscard]] std::size_t capacity() const noexcept;
  // Gives up the live state of up to `max_slots` idle slots to free their
  // demand-paged device memory, least valuable first. Checkpoints keep
  // everything they cover; only generated tokens beyond them are lost. Returns
  // how many slots released memory. Called by the runner on a shortage.
  [[nodiscard]] std::size_t ReclaimIdle(std::size_t max_slots = 1);
  // Preemption: the idle slot whose live frontier is exactly `tokens` (left by
  // a suspended request) is captured as a checkpoint (to disk when it exceeds
  // the RAM budget), then its device memory is released. Returns false, with
  // the slot and its live frontier untouched, when the capture fails or no
  // such slot exists; the request can then resume as a plain frontier hit.
  [[nodiscard]] bool ReleaseFrontier(std::vector<ContinuationToken> tokens,
                                     std::size_t* captured_bytes = nullptr);
  // Idle spill: every idle slot whose live frontier holds at least
  // `min_tokens` and has been unused for `min_idle` is captured to disk and its
  // device memory released (at most `max_slots` per call, longest idle first).
  // The next request for that conversation restores it from the checkpoint.
  // A capture that fails leaves the slot untouched. Does nothing unless a disk
  // cache exists and the RAM tier is off (a RAM copy frees nothing on unified
  // memory). Returns the number of slots released. Blocks for the write.
  /// True if an idle slot holds a live frontier of at least `min_tokens` that
  /// `prompt` continues (a retry or the next turn of that conversation).
  [[nodiscard]] bool ContinuesIdleFrontier(std::span<const ContinuationToken> prompt,
                                           std::size_t min_tokens) const;
  [[nodiscard]] std::size_t ReleaseIdle(std::chrono::seconds min_idle,
                                        std::size_t min_tokens,
                                        std::size_t max_slots = 1);
  // RAM the cache may retain after host limits; zero with the RAM cache off.
  [[nodiscard]] std::size_t ram_budget() const noexcept;

private:
  // Captures an idle slot's live frontier as a checkpoint (to disk when it
  // exceeds the RAM budget) before ReclaimIdle gives the slot up.
  // `context` carries the input identity the frontier was stored under (see
  // ContextForFrontier); null looks it up as a plain prompt.
  [[nodiscard]] bool SpillLiveFrontier(
      std::vector<ContinuationToken> tokens, std::size_t* captured_bytes = nullptr,
      std::shared_ptr<const TextPromptContext> context = nullptr);
  /// Before a request takes a slot cold, saves the frontier it would replace
  /// to the disk cache if no checkpoint covers it (a long cancelled prefill, a
  /// deep conversation), so the work is not thrown away.
  void PreserveBeforeColdAssignment(std::span<const ContinuationToken> prompt);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server
#endif
