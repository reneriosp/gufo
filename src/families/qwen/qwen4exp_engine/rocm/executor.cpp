#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <gufo/ext/platform/tuning.hpp>
#include "src/families/qwen/qwen4exp_engine/rocm/kv_format.hpp"
#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/cuda_stage.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/stage_observer.hpp"

#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  if (owner_ != nullptr) {
    owner_->ObserverForget(this);
    if (owner_->cuda_stage_)
      owner_->cuda_stage_->Forget(this);
  }
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  (void)hipFree(rollback_table_);
  (void)hipFree(ring_allocation_);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  state_.reset();
}

Session& Session::Holder(std::uint32_t layer) {
  return back_ && layer >= owner_->layer_end() ? *back_ : *this;
}
const Session& Session::Holder(std::uint32_t layer) const {
  return back_ && layer >= owner_->layer_end() ? *back_ : *this;
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  if (back_) {
    ScopedDevice device_scope(owner_->back_->device());
    back_->RestoreVisionLayout(layout, owner_->back_->stream());
  }
  ScopedDevice device_scope(owner_->device());
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  if (back_) {
    ScopedDevice device_scope(owner_->back_->device());
    back_->PrepareVision(owner_->back_->stream());
  }
  ScopedDevice device_scope(owner_->device());
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (owner_->cuda_stage_ && prompt && !prompt->images.empty())
    throw std::runtime_error(
        "image prompts are not available while the CUDA layer stage "
        "(GUFO_CUDA_STAGE) is on");
  ScopedDevice device_scope(owner_->device());
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  if (back_) {
    // The back's attention layers need the same position layout; the image
    // embeddings themselves are injected only at the front's embedding.
    ScopedDevice back_scope(owner_->back_->device());
    back_->RestoreVisionLayout(vision_input_.layout(), owner_->back_->stream());
  }
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  if (back_)
    back_->SetCancellationCheck(check);
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  // This leaves out the demand-mapped pages on purpose: the admission claim
  // (StateAccount) covers them, and measured state must not exceed it.
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats +=
          std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() +
          std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (dflash2())  // the drafter's window (PrefillCheckpoint::dflash_window)
    floats += std::size_t{kDflashPrefillRows} * c.hidden_size / 2;
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (back_ != nullptr)
    return false;
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  if (!MaterializeGdn(source, error_msg))
    return nullptr;
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (back_ != nullptr) {
    AssignError(error_msg,
                "prefill checkpoints are not available when the "
                "layers are split across two devices");
    return nullptr;
  }
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ = c.compress_ratio > 0 && view.position_ > c.indexer_top_k
                     ? view.position_ / c.compress_ratio
                     : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = view.mtp_.position > c.indexer_top_k
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto recurrent =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_) {
    view.mtp_.target_hidden = storage;
    storage += std::size_t{options_.max_speculative} * c.HcDim();
  }
  if (dflash2())
    checkpoint->dflash_window = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  // Every caller discards or overwrites the recurrent state.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = owner_->RollbackBytes(depth);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_mtp) {
  if (back_)
    back_->Reset(reuse_mtp);
  if (owner_ != nullptr && owner_->cuda_stage_)
    owner_->cuda_stage_->Reset(this);
  ScopedDevice device_scope(owner_->device());
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP requests allocate and record those shapes again. Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             c.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

Executor::~Executor() {
  ReleaseRetryBackup();
  for (auto* table : npu_whole_table_) {
    if (table != nullptr)
      (void)hipFree(static_cast<void*>(table));
  }
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(prefetch_stream_);
  if (beside_stream_ != nullptr)
    (void)hipStreamDestroy(beside_stream_);
  if (stream_ != nullptr) {
    qwen4exp_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

bool Executor::AllocateScratch(std::size_t T, Scratch* out,
                               std::string* error_msg) {
  // The second bank of the two-bank NPU prefill: a copy of the narrow set
  // (the per-layer scratch that is not indexed by row is shared, since layers
  // run one at a time on the stream) with buffers of its own for every row.
  *out = narrow_s_;
  auto& a = allocations_;
  if (!CarveRowScratch(*out, T, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg);
      }))
    return false;
  // Its own logits: the narrow set's belong to the first bank.
  out->logits = Alloc<float>(
      a, static_cast<std::size_t>(options_.max_logit_rows) * config().vocab_size,
      error_msg);
  return out->logits != nullptr;
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  if (options.ops == nullptr) {
    AssignError(error_msg, "executor needs an operator table");
    return nullptr;
  }
  ScopedDevice device_scope(model.slice().device);
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->pipeline_rows_ = options.pipeline_rows;
  e->narrow_batch_ =
      options.narrow_batch == 0
          ? e->options_.max_batch
          : std::min(options.narrow_batch, e->options_.max_batch);
  if (e->narrow_batch_ < e->options_.max_batch) {
    // Wide passes run on their own scratch, mapped only while they run
    // (#952). Without demand mapping, every pass is narrow.
    e->scratch_arena_ = gufo::mem::ScratchArena::Reserve(
        std::size_t{e->options_.max_batch} * kArenaRowBytesBound, error_msg);
    if (!e->scratch_arena_)
      e->options_.max_batch = e->narrow_batch_;
  }
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (qwen4exp_mmq_init(std::max(model.slice().device, 0)) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->speculative() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                 "MTP argmax preparation", error_msg))
    return nullptr;
  if (e->dflash2()) {
    const std::size_t row = std::size_t{d2::kFeat} * sizeof(_Float16);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_small_),
                         kWideRows * row),
               "DFlash2 features", error_msg) ||
        !Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_wide_),
                         (kMaxPassCheckpoints + 1) * kDflashPrefillRows * row),
               "DFlash2 features", error_msg))
      return nullptr;
  }
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreate(&e->prefetch_stream_), "prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->beside_stream_, hipStreamNonBlocking),
             "parked session stream", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  if (KvFp8() && c.rope_scaling.Enabled()) {
    if (error_msg)
      *error_msg = "GUFO_KV_BITS=8 does not support YaRN rope scaling (it re-rotates cached 16-bit keys)";
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  // Pinned host staging serves both scratch sets: T is the widest pass.
  const std::size_t T = e->options_.max_batch;
  const std::size_t Tn = e->narrow_batch_;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(Tn)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, Tn, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  e->hc_fused_state_ = Alloc<std::uint8_t>(
      a, e->options_.ops->hc_mix_q8_fused_state_bytes(), error_msg);
  e->gdn_fused_state_ = Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  e->indexer_fused_state_ =
      Alloc<std::uint8_t>(a, IndexerFusedStateBytes(), error_msg);
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    void* pinned = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_rows_.resize(T * c.ple_heads);
    if (ngram)
      ngram->ReserveGather(T * c.ple_heads);
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!e->CarveRowScratch(s, Tn, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg);
      }))
    return nullptr;
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles,
                   3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->tiles_host_capacity_ = 3 * RoutedTileCapacity(slots, c);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  const std::size_t first_owned =
      std::min<std::size_t>(model.slice().first, model.layers().size() - 1);
  e->wide_mixer_ =
      c.hc_count == 4 && c.hidden_size % 32 == 0 && !model.layers().empty() &&
      model.layers()[first_owned].hc_ffn.down.type == GgmlType::kQ8_0;
  if (NpuGemm* npu = model.npu(); npu != nullptr) {
    std::string npu_error;
    constexpr std::uint32_t kMaxGroups = 4;
    const std::uint32_t groups = std::clamp<std::uint32_t>(
        e->options_.max_batch / npu->tokens(), 1, kMaxGroups);
    for (std::uint32_t g = 0; g < groups; ++g) {
      const int a = npu->NewBuffer(npu->ABytes(), &npu_error);
      const int a_lo = npu->NewBuffer(npu->ABytes(), &npu_error);
      bool ok = a >= 0 && a_lo >= 0;
      std::vector<int> cs;
      for (std::uint32_t i = 0; i < kNpuSlicesMax && ok; ++i) {
        const int id = npu->NewBuffer(npu->CBytes(), &npu_error);
        ok = id >= 0;
        cs.push_back(id);
      }
      if (!ok) {
        e->npu_a_.clear();
        e->npu_a_lo_.clear();
        e->npu_c_.clear();
        std::fprintf(stderr, "NPU buffers unavailable: %s\n",
                     npu_error.c_str());
        break;
      }
      e->npu_a_.push_back(a);
      e->npu_a_lo_.push_back(a_lo);
      e->npu_c_.insert(e->npu_c_.end(), cs.begin(), cs.end());
    }
  }
  if (NpuGemm* npu = model.npu();
      npu != nullptr && WholeNpuEnv() && TwoBankEnv()) {
    std::string npu_error;
    const std::uint32_t bank_rows = e->options_.max_batch / 2;
    if (npu->tokens() != 0 && bank_rows >= npu->tokens()) {
      const std::uint32_t groups =
          std::clamp<std::uint32_t>(bank_rows / npu->tokens(), 1, 3);
      bool ok = true;
      for (std::size_t bank = 0; bank < 2 && ok; ++bank) {
        for (std::uint32_t g = 0; g < groups && ok; ++g) {
          const int a = npu->NewBuffer(npu->ABytes(), &npu_error);
          ok = a >= 0;
          if (!ok)
            break;
          e->npu_whole_a_[bank].push_back(a);
          for (std::uint32_t i = 0; i < kNpuSlicesMax && ok; ++i) {
            const int cid = npu->NewBuffer(npu->CBytes(), &npu_error);
            ok = cid >= 0;
            e->npu_whole_c_[bank].push_back(cid);
          }
        }
      }
      if (!ok) {
        for (auto& v : e->npu_whole_a_)
          v.clear();
        for (auto& v : e->npu_whole_c_)
          v.clear();
        std::fprintf(stderr, "NPU two-bank buffers unavailable: %s\n",
                     npu_error.c_str());
      } else {
        e->npu_whole_groups_ = groups;
        e->npu_whole_enabled_ = true;
        // Device tables of the C streams' GPU pointers, [group][16 slices].
        for (std::size_t bank = 0; bank < 2 && e->npu_whole_enabled_; ++bank) {
          std::vector<const std::uint8_t*> table;
          for (const int cid : e->npu_whole_c_[bank]) {
            table.push_back(
                static_cast<const std::uint8_t*>(npu->Staged(nullptr, cid)));
          }
          const std::size_t bytes = table.size() * sizeof(table[0]);
          void* dev = nullptr;
          if (hipMalloc(&dev, bytes) == hipSuccess &&
              hipMemcpy(dev, table.data(), bytes, hipMemcpyHostToDevice) ==
                  hipSuccess) {
            e->npu_whole_table_[bank] = static_cast<const std::uint8_t**>(dev);
          } else {
            if (dev != nullptr)
              (void)hipFree(dev);
            e->npu_whole_enabled_ = false;
          }
        }
        // Allocate the second bank now: a failure here disables two-bank
        // prefill instead of failing a request later.
        if (e->npu_whole_enabled_) {
          std::string bank_error;
          // The second bank copies the narrow set's shared buffers: publish
          // what exists so far (the MTP buffers come later and are not
          // used by prefill passes).
          e->narrow_s_ = s;
          if (!e->EnsureBankBScratch(&bank_error)) {
            std::fprintf(stderr, "two-bank prefill disabled: %s\n",
                         bank_error.c_str());
            e->npu_whole_enabled_ = false;
          }
        }
      }
    }
  }
  if (model.has_mtp() || e->dflash2()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    s.draft_head_ids = Alloc<std::int32_t>(a, kDraftHeadRows, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             2 * sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    const auto rows = std::min<std::size_t>(7, e->options_.max_speculative - 1);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto mask_words = (c.vocab_size + 31U) / 32U;
      e->verification_allowed_masks_ =
          Alloc<std::uint32_t>(a, rows * mask_words, error_msg);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ =
          Alloc<sampling::LogitCandidate>(a, candidates, error_msg);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_allowed_masks_host_,
                     rows * mask_words * sizeof(std::uint32_t)),
                 "pinned verification constraint masks", error_msg) ||
          !Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  e->narrow_s_ = s;
  e->scratch_rows_ = e->narrow_batch_;
  if (e->scratch_arena_) {
    // Wide passes run on a second set of the row buffers, whose pages are
    // mapped only while such passes run; every other buffer is shared.
    e->wide_s_ = s;
    if (!e->CarveRowScratch(e->wide_s_, T, [&](std::size_t bytes) {
          return e->scratch_arena_->Take(bytes, 0, error_msg);
        }))
      return nullptr;
  }
  // Stages attach once the executor's scratch exists, before the first
  // pass (CalibrateDecodeOverlap runs MoE layers).
  {
    namespace fn = ext::qwen::qwen4exp;
    static fn::Stages gguf_stages;
    e->stages_ = options.stages != nullptr ? options.stages : &gguf_stages;
    // An extension's stages may read the recurrent state themselves.
    e->lazy_rollback_ = options.stages == nullptr ||
                        typeid(*options.stages) == typeid(fn::Stages);
    e->stage_impl_.executor = e.get();
    const auto& layers = model.layers();
    e->stage_layers_.reserve(layers.size());
    for (std::size_t il = 0; il < layers.size(); ++il)
      e->stage_layers_.push_back(
          fn::LayerAccess::Make(&layers[il], static_cast<std::uint32_t>(il)));
    const fn::Limits limits{
        e->options_.max_batch,
        e->narrow_batch_,
        e->options_.max_context,
        e->stage_layers_,
        ToTensor(model.output()),
        model.has_mtp() ? fn::LayerAccess::Make(&model.mtp(), fn::Layer::kMtp)
                        : fn::Layer{}};
    const std::size_t bytes = e->stages_->ScratchBytes(limits);
    if (bytes != 0) {
      if (!Check(hipMalloc(&e->stage_scratch_, bytes), "stage scratch",
                 error_msg))
        return nullptr;
      e->allocations_.push_back(e->stage_scratch_);
    }
    if (!e->stages_->Attach({e->stage_scratch_, bytes, e->stream_, limits},
                            error_msg))
      return nullptr;
    e->prompt_layer_hook_ = (e->stages_->Hooks() & fn::kPromptLayers) != 0;
    if (e->prompt_layer_hook_)
      e->prompt_layers_ = layers;
  }
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (issue #1107), the prefetch would too.
  e->decode_prefetch_ = e->decode_overlap_;
  // GUFO_CUDA_STAGE_OBSERVE (default off): shadow some layers on the CUDA stage.
  e->observer_ = StageObserver::MaybeCreate(model, e->layer_begin(),
                                            e->layer_end(),
                                            e->options_.max_context);
  return e;
}

void Executor::ObserverForget(const Session* session) const {
  if (observer_)
    observer_->Forget(session);
}

void Executor::ObserverResync(Session& session, std::uint32_t position,
                              std::uint32_t blocks,
                              std::uint32_t first_position,
                              std::uint32_t first_block) const {
  if (!observer_)
    return;
  // Chained recurrent-state rewrites and a pending rollback are applied first.
  std::string error;
  if (!MaterializeGdn(session, &error)) {
    observer_->Disable("cannot settle the recurrent state: " + error);
    return;
  }
  StageObserver::State state;
  state.position = position;
  state.blocks = blocks;
  state.first_position = first_position;
  state.first_block = first_block;
  state.index_capacity = session.index_capacity_;
  for (std::uint32_t il = observer_->first(); il < observer_->end(); ++il) {
    const auto& lin = session.linear_[il];
    const auto& att = session.attention_[il];
    state.layers.push_back({lin.conv_state, lin.state, att.k_cache, att.v_cache,
                            att.index_k, att.block_k});
  }
  observer_->Import(state);
}

ext::qwen::qwen4exp::Layer Executor::LayerHandle(
    const DeviceLayer& l) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  const auto& layers = model_->layers();
  if (&l >= layers.data() && &l < layers.data() + layers.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - layers.data()));
  if (!prompt_layers_.empty() && &l >= prompt_layers_.data() &&
      &l < prompt_layers_.data() + prompt_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - prompt_layers_.data()));
  return fn::LayerAccess::Make(&l, fn::Layer::kMtp);
}

ext::qwen::qwen4exp::StageContext Executor::StageCtx(
    const DeviceLayer* l, std::uint32_t n_tokens,
    std::string* error_msg) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  return {
      stream_,         prefill_phase ? fn::Phase::kPrompt : fn::Phase::kDecode,
      n_tokens,        l != nullptr ? LayerHandle(*l) : fn::Layer{},
      stage_defaults_, stage_scratch_,
      error_msg};
}

bool Executor::StageLinear(const DeviceTensor& w,
                           const ext::qwen::qwen4exp::LinearInput& in,
                           float* out, std::uint32_t n_tokens,
                           std::string* error_msg) const {
  return stages_->Linear(StageCtx(nullptr, n_tokens, error_msg), ToTensor(w),
                         in, out);
}

bool Executor::StageGroup(std::span<const ext::qwen::qwen4exp::LinearJob> jobs,
                          const ext::qwen::qwen4exp::LinearInput& in,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return stages_->LinearGroup(StageCtx(nullptr, n_tokens, error_msg), jobs, in);
}

bool Executor::PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                           const DeviceLayer** layer,
                           std::string* error_msg) const {
  namespace fn = ext::qwen::qwen4exp;
  fn::LayerEdit edit = fn::LayerAccess::MakeEdit(&prompt_layers_[il], il);
  fn::StageContext ctx = StageCtx(&prompt_layers_[il], n_tokens, error_msg);
  bool use = false;
  if (!stages_->PromptLayer(ctx, edit, &use))
    return false;
  if (use)
    *layer = &prompt_layers_[il];
  return true;
}

bool Executor::CarveRowScratch(
    Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) const {
  return LayoutRowScratch(config(), model_->max_half_cols(),
                          model_->max_q8_cols(), mask_words_,
                          model_->has_mtp(), s, T, allocate);
}

// The row scratch layout as a function of the geometry alone, so a planner can
// run it with a counting `allocate` before any executor (or weight) exists.
bool Executor::LayoutRowScratch(
    const Config& c, std::size_t max_half_cols, std::size_t max_q8_cols,
    std::uint32_t mask_words, bool has_mtp, Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) {
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(count);
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  s.tokens = i32(T);
  s.x_half = bytes(T * max_half_cols * sizeof(std::uint16_t));
  s.x_q8t = bytes(Q8TiledBytes(T, max_q8_cols));
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * hc_dim * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return false;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(slots);
  s.ids_cold = i32(slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (has_mtp) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

std::uint64_t Executor::RowScratchBytes(const Config& c,
                                        std::size_t max_half_cols,
                                        std::size_t max_q8_cols,
                                        std::uint32_t context, bool has_mtp,
                                        std::size_t rows, std::size_t align) {
  std::uint64_t total = 0;
  Scratch scratch{};
  alignas(256) static std::uint8_t fake[256];
  (void)LayoutRowScratch(
      c, max_half_cols, max_q8_cols, c.SparseMaskWords(context), has_mtp,
      scratch, rows, [&](std::size_t bytes) -> void* {
        total += (bytes + align - 1) / align * align;
        return fake;
      });
  return total;
}

bool Executor::AcquireWidePasses() const {
  if (!scratch_arena_)
    return false;
  if (scratch_arena_->transient_mapped())
    return true;
  // The wide set plus room for what the pass maps itself (its K/V and
  // checkpoint pages) must fit the device heap after the state promised to
  // sessions, and leave the host its free floor. Mapping may reclaim clean
  // page cache: 55-91 ms for the 4.6 GiB set with no compaction stalls,
  // while only prefills run. The RAM cache's pages are pinned and stay.
  const std::size_t bytes = scratch_arena_->transient_bytes() + kWidePassSpare;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (gufo::mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (free_bytes < bytes ||
      gufo::mem::HostAvailableBytes() < gufo::mem::HostFreeFloorBytes() + bytes)
    return false;
  return scratch_arena_->MapTransient(nullptr);
}

void Executor::ReleaseWidePasses() const {
  // Nothing reads the wide set once the pass that used it returned: only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work (10-15 ms measured).
  if (!scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return;
  scratch_arena_->ReleaseTransient();
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& all_layers = model_->layers();
  const std::span<const DeviceLayer> layers(all_layers.data() + layer_begin(),
                                            layer_end() - layer_begin());
  // Only Q8_0 shared experts overlap (see Moe).
  if (std::none_of(layers.begin(), layers.end(), [](const DeviceLayer& l) {
        return l.shexp_gate.type == GgmlType::kQ8_0 &&
               l.shexp_up.type == GgmlType::kQ8_0 &&
               l.shexp_down.type == GgmlType::kQ8_0;
      }))
    return true;
  // GUFO_DECODE_OVERLAP=0/1 skips the calibration. Layers whose hot experts
  // live on the expert helper cannot run before it is attached: they are left
  // out, and with too few left the calibration is skipped as well.
  if (const char* v = std::getenv("GUFO_DECODE_OVERLAP");
      v != nullptr && v[0] != '\0') {
    decode_overlap_ = std::atoi(v) != 0;
    return true;
  }
  std::vector<const DeviceLayer*> usable;
  for (const auto& l : layers)
    if (!l.cold_only)
      usable.push_back(&l);
  if (usable.size() < 4) {
    decode_overlap_ = true;
    return true;
  }
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays. The fork/join cost shows up in eager
  // passes too, so they rank the layouts the same way (Windows/TheRock 10.0:
  // eager 9.8 ms serial vs 12.7 ms overlapped, replays 8.9 vs 12.9 ms).
  // Capturing a graph this early instead left that process's decode about
  // 0.7% slower. Alternate the layouts and keep each one's fastest pass; the
  // first round grows the GEMM tier's arena and is not timed.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const DeviceLayer* l : usable) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (!Moe(*l, s_.mixed, s_.block_out, 1, error_msg))
          return false;
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg))
        return false;
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  if (std::getenv("GUFO_DECODE_OVERLAP_REPORT") != nullptr)
    std::fprintf(
        stderr,
        "decode overlap calibration: %s (serial %.2f ms, overlapped %.2f ms)\n",
        decode_overlap_ ? "overlapped" : "serial", best[0] * 1e3,
        best[1] * 1e3);
  return true;
}

bool Executor::SetBack(std::unique_ptr<Executor> back, std::string* error_msg) {
  if (back == nullptr || back_ != nullptr) {
    AssignError(error_msg, "layer split needs exactly one back executor");
    return false;
  }
  const auto& c = config();
  // With a CUDA layer stage the back starts where the stage ends.
  const std::uint32_t back_first =
      cuda_stage_ ? cuda_stage_->end() : layer_end();
  if (layer_begin() != 0 || layer_end() >= c.num_layers ||
      back->layer_begin() != back_first || back->layer_end() != c.num_layers ||
      back->options_.max_batch != options_.max_batch) {
    AssignError(error_msg, "the two executors do not cover the layers once");
    return false;
  }
  if (model_->npu() != nullptr || back->model_->npu() != nullptr) {
    AssignError(error_msg, "the NPU cannot be used when the layers are split");
    return false;
  }
  // The residual rows travel through pinned host memory both devices map.
  ScopedDevice device_scope(back->device());
  // Three buffers (see split_res_).
  for (auto& buffer : split_res_) {
    void* pinned = nullptr;
    if (!Check(back->host_allocations_.Allocate(
                   &pinned,
                   std::size_t{options_.max_batch} * c.HcDim() * sizeof(float),
                   hipHostMallocPortable | hipHostMallocMapped |
                       hipHostMallocCoherent),
               "pinned split residual buffer", error_msg))
      return false;
    buffer = static_cast<float*>(pinned);
  }
  if (cuda_stage_) {
    void* pinned = nullptr;
    if (!Check(back->host_allocations_.Allocate(
                   &pinned,
                   std::size_t{options_.max_batch} * c.HcDim() * sizeof(float),
                   hipHostMallocPortable | hipHostMallocMapped |
                       hipHostMallocCoherent),
               "pinned split residual buffer (stage)", error_msg))
      return false;
    split_res_stage_ = static_cast<float*>(pinned);
    // The card reads and writes these rows by DMA (before they are freed, the
    // stage unregisters them: it is destroyed first).
    for (float* buffer : {split_res_[0], split_res_[1], split_res_stage_})
      (void)cuda_stage_->RegisterHostBuffer(
          buffer, std::size_t{options_.max_batch} * c.HcDim() * sizeof(float),
          nullptr);
    if (const char* rows = std::getenv("GUFO_CUDA_STAGE_PART_ROWS");
        rows != nullptr && rows[0] != '\0')
      stage_part_rows_ = static_cast<std::uint32_t>(std::max(0, std::atoi(rows)));
    else
      stage_part_rows_ = 1024;
    if (stage_part_rows_ != 0)
      stage_part_rows_ = std::max<std::uint32_t>(
          96, stage_part_rows_ / std::max<std::uint32_t>(c.compress_ratio, 1) *
                  std::max<std::uint32_t>(c.compress_ratio, 1));
  }
  back->res_in_host_ = split_res_[2];
  res_out_host_ = split_res_[2];
  res_out_prefill_ = split_res_[0];
  back_owner_ = std::move(back);
  back_ = back_owner_.get();
  return true;
}

bool Executor::SetCudaStage(std::unique_ptr<CudaLayerStage> stage,
                            std::string* error_msg) {
  if (!stage || cuda_stage_ != nullptr || back_ != nullptr ||
      layer_begin() != 0 || stage->first() != layer_end() ||
      stage->end() >= config().num_layers) {
    AssignError(error_msg,
                "the CUDA layer stage must follow the front layers and "
                "precede the back executor's");
    return false;
  }
  if (helper_ != nullptr || model_->npu() != nullptr) {
    AssignError(error_msg,
                "the CUDA layer stage cannot be combined with the expert "
                "split or the NPU");
    return false;
  }
  cuda_stage_ = std::move(stage);
  return true;
}

bool Executor::RunCudaStage(const Session& session, std::uint32_t n,
                            ForwardMode mode, float* rows,
                            std::string* error_msg) const {
  if (rows == nullptr || n > session.position_) {
    AssignError(error_msg, "CUDA layer stage: no residual buffer for this pass");
    return false;
  }
  return cuda_stage_->Forward(&session, session.position_ - n, n,
                              mode == ForwardMode::kVerify, rows, error_msg);
}

bool Executor::SetExpertHelper(std::unique_ptr<IExpertHelper> helper,
                               std::string* error_msg) {
  if (back_ != nullptr || !helper) {
    AssignError(error_msg,
                "the expert split and the layer split cannot be combined");
    return false;
  }
  for (const auto& layer : model_->layers())
    main_freed_ = main_freed_ || layer.cold_only;
  const char* wide = std::getenv("GUFO_EXPERT_WIDE");
  // The wide (prefill) route: needed when the main device left experts out;
  // otherwise off by default (it moves about half the prefill picks to the
  // helper but measured no prefill gain; GUFO_EXPERT_WIDE=1 enables it).
  if ((main_freed_ || (wide != nullptr && std::atoi(wide) != 0)) &&
      !helper->EnableWide(options_.max_batch, error_msg))
    return false;
  helper_ = std::move(helper);
  return true;
}

bool Executor::SetPrefillBack(std::unique_ptr<Executor> back,
                              std::string* error_msg) {
  if (back_ == nullptr || back == nullptr || back_prefill_ != nullptr ||
      back->model_ != back_->model_ ||
      back->options_.max_batch != back_->options_.max_batch) {
    AssignError(error_msg, "the prefill back executor must mirror the back");
    return false;
  }
  back->executor_id_ = 1;
  back->res_in_host_ = split_res_[0];
  back_prefill_owner_ = std::move(back);
  back_prefill_ = back_prefill_owner_.get();
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  ScopedDevice device_scope(device());
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  // With a split the draft block, and so MTP state, lives on the back.
  s->mtp_enabled_ =
      mode == core::SessionMode::kSpeculative && model_->has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  // K/V keeps a fixed address for the whole context, backed by pages as
  // positions are written (EnsureKv); the account charges them to the
  // shared state budget (#715), and its margin covers the tile EnsureKv
  // backs past the frontier. Pooled keys are regions backed whole, so
  // checkpoints share their pages like the K/V's.
  const SessionStateLayout layout = DeclareSessionState(mode, max_context);
  s->state_ = gufo::mem::SessionState::Create(layout.state, error_msg);
  if (!s->state_)
    return nullptr;
  const auto& state = *s->state_;
  s->account_ = state.account();
  s->allocated_bytes_ = state.allocated_bytes();
  for (std::uint32_t il = layer_begin(); il < layer_end(); ++il) {
    const auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state = state.data<float>(ids.conv);
      l.state = state.data<float>(ids.state);
    } else {
      auto& at = s->attention_[il];
      at.k_cache = state.data<__half>(ids.k);
      at.v_cache = state.data<__half>(ids.v);
      at.index_k = state.data<float>(ids.index_k);
      at.block_k = state.data<__half>(ids.block_k);
      s->kv_regions_.push_back(state.region(ids.k));
      s->kv_regions_.push_back(state.region(ids.v));
      s->pooled_regions_.push_back(state.region(ids.block_k));
    }
  }
  if (layout.ple_history)
    s->ple_history_ = state.data<float>(*layout.ple_history);
  s->control_ = state.data<Session::Control>(layout.control);
  if (layout.mtp) {
    const auto& ids = *layout.mtp;
    s->mtp_.target_hidden = state.data<float>(layout.mtp_target_hidden);
    s->mtp_.k_cache = state.data<__half>(ids.k);
    s->mtp_.v_cache = state.data<__half>(ids.v);
    s->mtp_.index_k = state.data<float>(ids.index_k);
    s->mtp_.block_k = state.data<__half>(ids.block_k);
    s->mtp_.h = state.data<float>(layout.mtp_h);
    s->mtp_kv_regions_.push_back(state.region(ids.k));
    s->mtp_kv_regions_.push_back(state.region(ids.v));
    s->mtp_pooled_regions_.push_back(state.region(ids.block_k));
    if (layout.mtp_draft_rows) {
      s->mtp_.draft_rows = state.data<std::uint8_t>(*layout.mtp_draft_rows);
      s->mtp_.draft_ids = state.data<std::int32_t>(layout.mtp_draft_ids);
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  if (back_ != nullptr) {
    s->back_ = back_->CreateSession(mode, max_context, error_msg);
    if (!s->back_)
      return nullptr;
  }
  if (cuda_stage_ && !cuda_stage_->Bind(s.get(), error_msg))
    return nullptr;
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (back_ != nullptr)
    return session.back_ != nullptr &&
           back_->AppendDraftRows(*session.back_, first, ids, error_msg);
  ScopedDevice device_scope(device());
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > speculative::kDraftVocabExtraRows ||
      ids.size() > speculative::kDraftVocabExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->draft_source();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (back_ != nullptr)
    return session.back_ != nullptr &&
           back_->ClearDraftRows(*session.back_, first, error_msg);
  ScopedDevice device_scope(device());
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > speculative::kDraftVocabExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == speculative::kDraftVocabExtraRows ||
         Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (speculative::kDraftVocabExtraRows - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->draft_source();
  table.data = session.mtp_.draft_rows;
  table.rows = speculative::kDraftVocabExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, bool use_sketch,
                           std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (use_sketch && sketch.codes != nullptr && prefix.type == GgmlType::kQ4_K &&
      prefix.format_state == nullptr) {
    // Exact logits for the rows that can hold the argmax, sketch logits for
    // the rest (DeviceModel::SetDraftVocab): the argmax is the dense head's,
    // and the confidence gate sums sketch terms for the tail (0.2% of
    // measured gate decisions differed from the dense head's).
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg))
      return false;
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
            logits, sketch.counters, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), kDraftSketchMargin, stream_) != 0) {
      AssignError(error_msg, "Q4_K draft head sketch failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  if (!Dense(DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  speculative::kDraftVocabExtraRows, stream_);
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (back_ != nullptr) {
    ScopedDevice device_scope(back_->device());
    if (session.back_ == nullptr ||
        !back_->EnsureRollback(*session.back_, depth, error_msg))
      return false;
  }
  ScopedDevice device_scope(device());
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear = OwnedLinearLayers();
  const std::size_t ple =
      HasPle() ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = layer_begin(); il < layer_end(); ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return UploadRollbackTable(session, error_msg);
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const auto& c = config();
  const std::size_t ring =
      kGdnChainSlots * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, layers * ring * sizeof(float)),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  // The rows' addresses for GdnPending, which captured graphs read at run
  // time: a graph recorded before these rows existed still finds them.
  const auto& c = config();
  if (session.rollback_table_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.rollback_table_,
                 2 * std::size_t{c.num_layers} * sizeof(RollbackRows)),
             "rollback table", error_msg))
    return false;
  std::vector<RollbackRows> table(2 * std::size_t{c.num_layers});
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[c.num_layers + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(hipStreamSynchronize(stream_), "rollback table", error_msg);
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      HasPle() ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      HasPle() ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::EnsureKv(Session& session, std::uint32_t trunk_end,
                        std::uint32_t mtp_end, std::string* error) const {
  // A layer split backs the second device's layers there; the draft block
  // (MTP state) lives on the back too.
  if (back_ != nullptr) {
    ScopedDevice device_scope(back_->device());
    if (session.back_ == nullptr ||
        !back_->EnsureKv(*session.back_, trunk_end, mtp_end, error))
      return false;
    mtp_end = 0;
  }
  const auto ensure = [&](const auto& regions, std::size_t end) {
    for (const auto& region : regions) {
      if (!region->Ensure(end + kKvTileRows, error))
        return false;
      region->MapAhead(end + kKvAheadRows);
    }
    return true;
  };
  // Pooled keys stay backed whole; a restore can leave pages to map again.
  const auto whole = [&](const auto& regions) {
    return std::ranges::all_of(regions, [&](const auto& region) {
      return region->Ensure(region->shape().rows, error);
    });
  };
  return ensure(session.kv_regions_, trunk_end) &&
         ensure(session.mtp_kv_regions_, mtp_end) &&
         whole(session.pooled_regions_) && whole(session.mtp_pooled_regions_);
}

void Executor::MapKvAhead(Session& session, std::uint32_t trunk_end,
                          std::uint32_t mtp_end) const {
  if (back_ != nullptr && session.back_ != nullptr) {
    ScopedDevice device_scope(back_->device());
    back_->MapKvAhead(*session.back_, trunk_end, mtp_end);
    mtp_end = 0;
  }
  for (const auto& region : session.kv_regions_)
    region->MapAhead(trunk_end + kKvAheadRows);
  for (const auto& region : session.mtp_kv_regions_)
    region->MapAhead(mtp_end + kKvAheadRows);
}

bool Executor::UnshareKv(Session& session, bool draft, std::uint32_t first,
                         std::uint32_t end, std::uint32_t kept,
                         std::uint32_t first_block, std::uint32_t end_block,
                         std::uint32_t kept_block, std::string* error) const {
  for (const auto& region :
       draft ? session.mtp_kv_regions_ : session.kv_regions_)
    if (!region->PrepareWrite(first, end, kept, error))
      return false;
  for (const auto& region :
       draft ? session.mtp_pooled_regions_ : session.pooled_regions_)
    if (!region->PrepareWrite(first_block, end_block, kept_block, error))
      return false;
  // Replaced pages reach the device, and get their copies, only now: one
  // barrier for every buffer. Two atomic reads when nothing was replaced.
  const auto& regions = draft ? session.mtp_kv_regions_ : session.kv_regions_;
  return regions.empty() || regions.front()->SettleRemaps(error);
}

Executor::SessionStateLayout Executor::DeclareSessionState(
    core::SessionMode mode, std::uint32_t max_context) const {
  const Config& c = config();
  SessionStateLayout layout(kKvTileRows);
  auto& state = layout.state;
  const std::size_t kv_row = c.AttentionKvDim() * KvElementBytes();
  const std::size_t index_bytes =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
      c.indexer_head_dim * sizeof(float);
  // Before sparse attention starts, pooling can lag by indexer_top_k rows
  // (the raw ring, index_k). Afterwards only an incomplete block precedes
  // the current batch; completed block keys stay in block_k, one row per
  // compressed block.
  const gufo::mem::RegionShape pooled{
      .row_bytes = c.indexer_head_dim * sizeof(__half),
      .rows = std::size_t{max_context} / c.compress_ratio + 1};
  const auto attention = [&] {
    SessionStateLayout::Layer ids;
    ids.k = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.v = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.index_k = state.Fixed(index_bytes);
    ids.block_k = state.Whole(pooled);
    return ids;
  };
  // A layer split declares only the layers this executor owns.
  layout.layers.resize(c.num_layers);
  for (std::uint32_t il = layer_begin(); il < layer_end(); ++il) {
    auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      ids.conv = state.Fixed(std::size_t{c.ssm_conv_kernel - 1} *
                             c.SsmConvChannels() * sizeof(float));
      ids.state = state.Fixed(std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim *
                              c.ssm_head_dim * sizeof(float));
    } else {
      ids = attention();
    }
  }
  if (HasPle())
    layout.ple_history = state.Fixed(std::size_t{c.PleConvHistory()} *
                                     c.HcDim() * sizeof(float));
  layout.control = state.Fixed(sizeof(Session::Control));
  // With a split the draft block, and so MTP state, lives on the back.
  if (mode == core::SessionMode::kSpeculative &&
      (model_->has_mtp() || dflash2())) {
    // Wide copy verification keeps every verified trunk hidden row for the
    // draft catch-up (target_hidden); h is the draft block's own row.
    layout.mtp_target_hidden = state.Fixed(
        std::size_t{std::max(options_.max_speculative, max_copy_rows())} *
        c.HcDim() * sizeof(float));
    layout.mtp = attention();
    layout.mtp_h = state.Fixed(std::size_t{c.HcDim()} * sizeof(float));
    if (!model_->draft_output().empty()) {
      layout.mtp_draft_rows =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                          model_->output_row_bytes() +
                      4096);
      layout.mtp_draft_ids =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                      sizeof(std::int32_t));
    }
  }
  return layout;
}

std::size_t Executor::RollbackBytes(std::uint32_t depth) const noexcept {
  if (depth == 0)
    return 0;
  const auto& c = config();
  const std::size_t linear = OwnedLinearLayers();
  const std::size_t attention = (layer_end() - layer_begin()) - linear;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t rollback_state =
      state + (depth - 1) * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                                 c.ssm_num_v_heads,
                                                 c.ssm_head_dim);
  return ((linear * conv + ple) * depth + linear * rollback_state) *
         sizeof(float);
}

std::size_t Executor::DemandMappedBytes(core::SessionMode mode,
                                        std::uint32_t max_context) const {
  if (!gufo::mem::DemandMapped())
    return 0;
  return DeclareSessionState(mode, max_context)
      .state.ContextBytes(gufo::mem::StateBytes::kPages);
}

std::size_t Executor::SessionBytes(core::SessionMode mode,
                                   std::uint32_t max_context,
                                   std::uint32_t rollback_depth) const {
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  return DeclareSessionState(mode, max_context).state.Bytes(count) +
         RollbackBytes(rollback_depth);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  const auto linear = OwnedLinearLayers();
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple = HasPle() ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes += mutable_bytes + (model_->has_mtp()
                                  ? std::size_t{options_.max_speculative} *
                                        c.HcDim() * sizeof(float)
                                  : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qwen4exp_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                                 static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  if (!dynamic_yarn_ || yarn_max_.original_context == 0) {
    return 1.0F;
  }
  if (end_position <= yarn_max_.original_context) {
    return 1.0F;
  }
  const std::size_t native = yarn_max_.original_context;
  const float level = static_cast<float>((end_position + native - 1) / native);
  return std::min(level, yarn_max_.factor);
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  ScopedDevice device_scope(device());
  // A layer split: the back's layers, draft block and rope constants follow.
  if (back_ != nullptr && (s.back_ == nullptr ||
                           !back_->SetYarnFactor(*s.back_, factor, error_msg)))
    return false;
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeRewrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeRewrite(true, 0, s.mtp_.position, 0,
                                         s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_, c.num_kv_heads,
                   c.head_dim, c.rotary_dim, 1, c.rope_theta, a.rope, from, to,
                   stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 c.num_kv_heads, c.head_dim, c.rotary_dim, 1, c.rope_theta,
                 mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (hipStreamSynchronize(stream_) != hipSuccess ||
      hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream) const {
  const Config& c = config();
  const auto heads = pooled ? 1U : c.num_kv_heads;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  if (back_ != nullptr && s.back_ != nullptr)
    back_->AdoptYarnFactor(*s.back_, factor);
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

}  // namespace gufo::models::qwen4exp::rocm
