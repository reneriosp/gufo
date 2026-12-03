// Partial KV swap of a session (docs: gufo-preemption-plan.md, section 13),
// on top of the shared session state (src/runtime/mem, src/runtime/hip
// state_region): the K/V regions are demand mapped and charged to the
// session's StateAccount, so releasing a tail is "write its rows, then
// StateAccount::TrimTo", and bringing it back is "Claim, Ensure, read rows".
// What a swap adds over the account is the file: upstream's reclaim drops
// pages, a preemption keeps the work.

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/mem/account.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

namespace {
void AssignError(std::string* error, const std::string& message) {
  if (error != nullptr)
    *error = message;
}
}  // namespace

#if defined(_WIN32)

Session::KvSwapOut Session::SwapOutKvTail(std::size_t, const std::string&,
                                          std::string* error) {
  AssignError(error, "partial KV swap is not supported on this platform");
  return {};
}

Session::KvSwapIn Session::SwapInKv(const std::string&, std::string* error) {
  AssignError(error, "partial KV swap is not supported on this platform");
  return KvSwapIn::kFailed;
}

#else

namespace {

constexpr std::uint64_t kKvSwapMagic = 0x4b56535741503032ULL;  // "KVSWAP02"
constexpr std::size_t kKvSwapPiece = std::size_t{32} << 20;
constexpr std::size_t kKvSwapSyncBytes = std::size_t{256} << 20;

bool WriteAll(int fd, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const char*>(data);
  while (bytes != 0) {
    const ssize_t n = ::write(fd, p, bytes);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    p += n;
    bytes -= static_cast<std::size_t>(n);
  }
  return true;
}

bool ReadAll(int fd, void* data, std::size_t bytes) {
  auto* p = static_cast<char*>(data);
  while (bytes != 0) {
    const ssize_t n = ::read(fd, p, bytes);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    p += n;
    bytes -= static_cast<std::size_t>(n);
  }
  return true;
}

}  // namespace

Session::KvSwapOut Session::SwapOutKvTail(std::size_t release_bytes,
                                          const std::string& file,
                                          std::string* error) {
  if (back_ != nullptr || account_ == nullptr || !gufo::mem::DemandMapped()) {
    AssignError(error, "the K/V is not demand mapped for this session");
    return {};
  }
  if (kv_swap_) {
    AssignError(error, "the session is already swapped out");
    return {};
  }
  // The context regions (K and V of each attention layer, trunk and draft):
  // the ones the account charges and TrimTo releases. The pooled indexer keys
  // are small, backed whole and shared with checkpoints, so they stay.
  std::vector<gufo::mem::Region*> regions;
  for (const auto* list : {&kv_regions_, &mtp_kv_regions_})
    for (const auto& region : *list)
      regions.push_back(region.get());
  const std::size_t mapped_total = account_->mapped_bytes();
  const std::size_t need = account_->need_tokens();
  if (release_bytes == 0 || mapped_total == 0 || regions.empty()) {
    AssignError(error, "nothing to release");
    return {};
  }
  // Keep the most tokens whose pages still leave at least `release_bytes`
  // to give back (the pages of every region for the first k tokens are what
  // TrimTo(k) retains).
  std::size_t lo = 0, hi = need;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo + 1) / 2;
    if (mapped_total > account_->BytesFor(mid) &&
        mapped_total - account_->BytesFor(mid) >= release_bytes)
      lo = mid;
    else
      hi = mid - 1;
  }
  const std::size_t keep_tokens = lo;
  KvSwap plan;
  plan.keep_tokens = keep_tokens;
  plan.need_tokens = need;
  std::size_t rows_total = 0;
  for (auto* region : regions) {
    const auto& shape = region->shape();
    if (shape.segments != 1) {
      AssignError(error, "a segmented state region cannot be swapped");
      return {};
    }
    const std::size_t first =
        account_->RowsFor(keep_tokens, 1, shape.rows);
    const std::size_t end = std::min(region->backed_rows(), shape.rows);
    plan.regions.push_back({std::min(first, end), end});
    rows_total += end - std::min(first, end);
  }
  if (rows_total == 0) {
    AssignError(error, "nothing to release");
    return {};
  }
  // Queued kernels may still read these pages (an unmap waits for them, a
  // copy does not).
  if (hipStreamSynchronize(owner_->stream()) != hipSuccess) {
    (void)hipGetLastError();
    AssignError(error, "could not wait for the stream before a KV swap");
    return {};
  }
  const int fd = ::open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    AssignError(error, "could not create the KV swap file");
    return {};
  }
  bool ok = true;
  {
    std::vector<std::uint64_t> header{kKvSwapMagic, plan.regions.size()};
    for (std::size_t i = 0; i < plan.regions.size(); ++i) {
      header.push_back(plan.regions[i].first);
      header.push_back(plan.regions[i].end);
      header.push_back(regions[i]->shape().row_bytes);
    }
    ok = WriteAll(fd, header.data(), header.size() * sizeof(std::uint64_t));
  }
  std::vector<char> staging(kKvSwapPiece);
  std::size_t since_sync = 0;
  for (std::size_t i = 0; ok && i < regions.size(); ++i) {
    const std::size_t row_bytes = regions[i]->shape().row_bytes;
    const auto* base = static_cast<const char*>(regions[i]->data());
    const std::size_t begin = plan.regions[i].first * row_bytes;
    const std::size_t finish = plan.regions[i].end * row_bytes;
    for (std::size_t offset = begin; ok && offset < finish;) {
      const std::size_t n = std::min(kKvSwapPiece, finish - offset);
      if (hipMemcpy(staging.data(), base + offset, n, hipMemcpyDeviceToHost) !=
          hipSuccess) {
        (void)hipGetLastError();
        ok = false;
        break;
      }
      ok = WriteAll(fd, staging.data(), n);
      offset += n;
      since_sync += n;
      if (ok && since_sync >= kKvSwapSyncBytes) {
        // Bound the dirty pages (host memory shares the unified pool).
        ok = ::fdatasync(fd) == 0;
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        since_sync = 0;
      }
    }
  }
  if (ok)
    ok = ::fdatasync(fd) == 0;
  (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  if (!ok) {
    (void)::unlink(file.c_str());
    AssignError(error, "writing the KV swap file failed");
    return {};
  }
  // Written and flushed: only now give the pages back.
  const std::size_t released = account_->TrimTo(keep_tokens);
  kv_swap_ = std::move(plan);
  return {released, mapped_total};
}

Session::KvSwapIn Session::SwapInKv(const std::string& file,
                                    std::string* error) {
  if (!kv_swap_ || account_ == nullptr) {
    AssignError(error, "the session is not swapped out");
    return KvSwapIn::kFailed;
  }
  std::vector<gufo::mem::Region*> regions;
  for (const auto* list : {&kv_regions_, &mtp_kv_regions_})
    for (const auto& region : *list)
      regions.push_back(region.get());
  if (regions.size() != kv_swap_->regions.size()) {
    AssignError(error, "the swapped session's regions changed");
    return KvSwapIn::kFailed;
  }
  const auto stream = owner_->stream();
  // Claim the state again and map every page first. A shortage leaves the
  // session as it was, swapped out, so the caller can try again when memory
  // frees up.
  const auto undo = [&] {
    (void)hipStreamSynchronize(stream);
    (void)account_->TrimTo(kv_swap_->keep_tokens);
  };
  if (!account_->Claim(kv_swap_->need_tokens)) {
    AssignError(error, "the state budget cannot hold the swapped tail yet");
    return KvSwapIn::kNoMemory;
  }
  for (std::size_t i = 0; i < regions.size(); ++i) {
    std::string ensure_error;
    if (!regions[i]->Ensure(kv_swap_->regions[i].end, &ensure_error)) {
      AssignError(error, "mapping the swapped tail failed: " + ensure_error);
      undo();
      return KvSwapIn::kNoMemory;
    }
  }
  const auto finish = [&](KvSwapIn result) {
    // Either way the pages are back, so the session is no longer "swapped".
    kv_swap_.reset();
    (void)::unlink(file.c_str());
    return result;
  };
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) {
    AssignError(error, "could not open the KV swap file");
    return finish(KvSwapIn::kFailed);
  }
  bool ok = true;
  std::vector<std::uint64_t> header(2 + 3 * regions.size());
  ok = ReadAll(fd, header.data(), header.size() * sizeof(std::uint64_t)) &&
       header[0] == kKvSwapMagic && header[1] == regions.size();
  for (std::size_t i = 0; ok && i < regions.size(); ++i)
    ok = header[2 + 3 * i] == kv_swap_->regions[i].first &&
         header[3 + 3 * i] == kv_swap_->regions[i].end &&
         header[4 + 3 * i] == regions[i]->shape().row_bytes;
  std::vector<char> staging(kKvSwapPiece);
  for (std::size_t i = 0; ok && i < regions.size(); ++i) {
    const std::size_t row_bytes = regions[i]->shape().row_bytes;
    auto* base = static_cast<char*>(regions[i]->data());
    const std::size_t begin = kv_swap_->regions[i].first * row_bytes;
    const std::size_t end = kv_swap_->regions[i].end * row_bytes;
    for (std::size_t offset = begin; ok && offset < end;) {
      const std::size_t n = std::min(kKvSwapPiece, end - offset);
      ok = ReadAll(fd, staging.data(), n);
      if (!ok)
        break;
      // Ordered after the pages' own clearing on this stream.
      if (hipMemcpyAsync(base + offset, staging.data(), n,
                         hipMemcpyHostToDevice, stream) != hipSuccess ||
          hipStreamSynchronize(stream) != hipSuccess) {
        (void)hipGetLastError();
        ok = false;
        break;
      }
      offset += n;
    }
  }
  (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  if (!ok) {
    AssignError(error, "reading the KV swap file failed");
    return finish(KvSwapIn::kFailed);
  }
  return finish(KvSwapIn::kRestored);
}

#endif  // _WIN32

}  // namespace gufo::models::qwen38_flash_next::rocm
