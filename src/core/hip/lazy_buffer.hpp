#ifndef GUFO_CORE_HIP_LAZY_BUFFER_HPP_
#define GUFO_CORE_HIP_LAZY_BUFFER_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gufo::hip {

/// Settings for demand-paged device buffers ("paged KV").
///
/// A LazyBuffer reserves a contiguous range of *virtual* address space for
/// the full capacity and backs it with physical pages only as the owner asks
/// for them. Kernels see one ordinary contiguous pointer, so they need no
/// block table and no indirection; the physical memory simply follows the
/// sequence length instead of the context limit.
///
/// Off by default. GUFO_PAGED_KV=1 enables it, GUFO_PAGED_KV_CHUNK_KIB sets
/// the physical page size (default 2048 KiB, rounded up to the device
/// allocation granularity).
///
/// Admission control sizes a session by SessionBytes(). With paging on, the
/// KV part of that claim is limited to GUFO_PAGED_KV_RESERVE_TOKENS positions
/// (default 32768) instead of the whole context. That is deliberate
/// overcommit: a session that grows past what the device can still back
/// fails its request with an error instead of being refused at startup.
struct LazyBufferSettings {
  bool enabled{false};
  std::size_t chunk_bytes{std::size_t{2} << 20};
  std::uint32_t reserve_rows{32768};
  /// Mapping a page is refused if it would leave less than this much device
  /// memory free (GUFO_PAGED_KV_FLOOR_MIB, default 2048). It keeps room for
  /// scratch and the driver, so KV growth cannot starve them.
  std::size_t floor_bytes{std::size_t{2048} << 20};
  /// On an integrated GPU the device pool is system RAM, and HIP reports it
  /// larger than the RAM the OS can actually give (115 GiB of GTT on a 124 GiB
  /// host), so its free figure stays high while the host is exhausted. A page
  /// is also refused if it would leave the host with less than this much
  /// available memory on top of the floor (GUFO_PAGED_KV_HOST_MARGIN_MIB,
  /// default 4096; 0 turns the host check off). GPU memory cannot be swapped,
  /// so without it growth ends in the kernel killing other programs.
  std::size_t host_margin_bytes{std::size_t{4096} << 20};
  /// Physical pages kept for reuse (GUFO_PAGED_KV_POOL_MIB, default 0 = off).
  /// With a pool, that much memory is allocated in the background right after
  /// paged KV starts (never delaying the server; a fragmented host hands out
  /// 2 MiB pages slowly), then kept. Pages a buffer gives back stay in the
  /// pool instead of returning to the OS, so growing a session never asks the
  /// kernel for fresh 2 MiB pages (on a fragmented host that stalls the GPU in
  /// memory compaction). The pool is memory this process keeps whether or not
  /// sessions use it; pages mapped from it do not count against the host
  /// margin.
  std::size_t pool_bytes{0};
  /// When a request cannot get pages, the serving cache may give up idle
  /// slots' live state to free theirs (GUFO_PAGED_KV_RECLAIM=0 turns it off).
  bool reclaim{true};
  /// A request backs its prompt plus this many of the tokens it may generate
  /// (capped by its own limit) when it starts, all or nothing, so a request
  /// that starts can finish a typical answer and a shortage shows up at the
  /// start, where it can wait. Beyond it, rows are backed as decoding goes
  /// and a shortage ends the answer early. GUFO_PAGED_KV_DECODE_RESERVE;
  /// 0 backs only the prompt.
  std::uint32_t decode_reserve_rows{4096};

  [[nodiscard]] static LazyBufferSettings FromEnvironment();
  /// The environment, read once. `enabled` is only true if the device also
  /// supports virtual memory management (a warning is logged once if not).
  [[nodiscard]] static const LazyBufferSettings& Active();
};

/// Pages currently idle in the pool (0 when the pool is off).
[[nodiscard]] std::size_t LazyBufferPoolBytes() noexcept;

/// True if the device supports the virtual memory management API.
[[nodiscard]] bool LazyBuffersSupported(int device = 0) noexcept;

class LazyBuffer {
public:
  /// Reserves `capacity_bytes` (rounded up to a whole chunk) and maps
  /// nothing. Returns null and sets `error` on failure.
  [[nodiscard]] static std::unique_ptr<LazyBuffer> Create(
      std::size_t capacity_bytes, std::size_t chunk_bytes, std::string* error);

  ~LazyBuffer();
  LazyBuffer(const LazyBuffer&) = delete;
  LazyBuffer& operator=(const LazyBuffer&) = delete;

  [[nodiscard]] void* data() const noexcept { return base_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t mapped() const noexcept {
    return mapped_chunks_ * chunk_;
  }
  /// Size of one physical page of this buffer.
  [[nodiscard]] std::size_t chunk_bytes() const noexcept { return chunk_; }

  /// Backs bytes [0, bytes) with zeroed physical memory, mapping whole
  /// chunks. Asking for more than capacity() clamps to it. The zeroing is
  /// ordered on `stream`, so work queued there afterwards sees it. On failure
  /// nothing already mapped is lost and false is returned with `error` set.
  [[nodiscard]] bool EnsureMapped(std::size_t bytes, hipStream_t stream,
                                  std::string* error);

  /// Returns whole chunks above `bytes` to the system. The caller must be
  /// sure that no queued work still touches them.
  void Trim(std::size_t bytes) noexcept;

private:
  LazyBuffer() = default;

  void* base_{nullptr};
  std::size_t capacity_{0};
  std::size_t chunk_{0};
  std::size_t mapped_chunks_{0};
  int device_{0};
  /// One physical allocation per mapped chunk, released with its mapping.
  std::vector<hipMemGenericAllocationHandle_t> handles_;
};

}  // namespace gufo::hip
#endif  // ENGINE_ENABLE_HIP
#endif  // GUFO_CORE_HIP_LAZY_BUFFER_HPP_
