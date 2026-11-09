#if defined(ENGINE_ENABLE_HIP)
#include "src/core/hip/lazy_buffer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <thread>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/hip/admission_query.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kDefaultChunkBytes = std::size_t{2} << 20;

void SetError(std::string* error, std::string_view what, hipError_t status) {
  if (error != nullptr) {
    *error = std::string(what) + ": " + hipGetErrorString(status);
  }
}

hipMemAllocationProp Properties(int device) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  return prop;
}

std::size_t RoundUp(std::size_t value, std::size_t unit) {
  return (value + unit - 1) / unit * unit;
}


// Physical pages kept for reuse. One chunk size and device: the first buffer
// created with pooling on decides it; a buffer with another chunk size does not
// use the pool.
struct PagePool {
  std::mutex mutex;
  std::vector<hipMemGenericAllocationHandle_t> free;
  std::size_t chunk{0};
  std::size_t capacity_chunks{0};
  int device{0};
  bool ready{false};
  // Fills the pool in the background; stopped and joined at exit.
  std::jthread filler;
};
PagePool& Pool() {
  static PagePool pool;
  return pool;
}

// Takes up to `count` pooled pages for a buffer with this chunk size.
std::size_t TakePooled(std::size_t chunk, std::size_t count,
                       std::vector<hipMemGenericAllocationHandle_t>& out) {
  auto& pool = Pool();
  const std::lock_guard lock(pool.mutex);
  if (!pool.ready || pool.chunk != chunk) {
    return 0;
  }
  const std::size_t take = std::min(count, pool.free.size());
  for (std::size_t i = 0; i < take; ++i) {
    out.push_back(pool.free.back());
    pool.free.pop_back();
  }
  return take;
}

// Keeps an unmapped page for reuse if there is room; false means release it.
bool GivePooled(std::size_t chunk, hipMemGenericAllocationHandle_t handle) {
  auto& pool = Pool();
  const std::lock_guard lock(pool.mutex);
  if (!pool.ready || pool.chunk != chunk ||
      pool.free.size() >= pool.capacity_chunks) {
    return false;
  }
  pool.free.push_back(handle);
  return true;
}

std::size_t PooledChunks(std::size_t chunk) {
  auto& pool = Pool();
  const std::lock_guard lock(pool.mutex);
  return pool.ready && pool.chunk == chunk ? pool.free.size() : 0;
}

// Starts filling the pool in the background. Each 2 MiB page can take
// milliseconds when the host is fragmented (the kernel tries to compact memory
// first), so filling must never delay the server: pages that are ready are
// used, and the buffers take fresh pages from the system for the rest.
void FillPool(const LazyBufferSettings& settings, int device) {
  hipMemAllocationProp prop = Properties(device);
  std::size_t granularity = 0;
  if (hipMemGetAllocationGranularity(&granularity, &prop,
                                     hipMemAllocationGranularityMinimum) !=
          hipSuccess ||
      granularity == 0) {
    (void)hipGetLastError();
    return;
  }
  const std::size_t chunk = RoundUp(
      settings.chunk_bytes == 0 ? kDefaultChunkBytes : settings.chunk_bytes,
      granularity);
  auto& pool = Pool();
  const std::lock_guard lock(pool.mutex);
  pool.chunk = chunk;
  pool.device = device;
  pool.capacity_chunks = settings.pool_bytes / chunk;
  pool.free.reserve(pool.capacity_chunks);
  pool.ready = true;
  pool.filler = std::jthread([device, chunk](std::stop_token stop) {
    (void)hipSetDevice(device);
    hipMemAllocationProp prop = Properties(device);
    auto& pool = Pool();
    for (;;) {
      if (stop.stop_requested()) {
        return;
      }
      {
        const std::lock_guard lock(pool.mutex);
        if (pool.free.size() >= pool.capacity_chunks) {
          break;
        }
      }
      hipMemGenericAllocationHandle_t handle{};
      if (hipMemCreate(&handle, chunk, &prop, 0) != hipSuccess) {
        (void)hipGetLastError();
        break;
      }
      const std::lock_guard lock(pool.mutex);
      pool.free.push_back(handle);
    }
    const std::lock_guard lock(pool.mutex);
    std::fprintf(stderr, "gufo: paged KV pool holds %zu MiB (asked for %zu MiB)\n",
                 pool.free.size() * chunk >> 20,
                 pool.capacity_chunks * chunk >> 20);
  });
}

}  // namespace

LazyBufferSettings LazyBufferSettings::FromEnvironment() {
  LazyBufferSettings settings;
  if (const char* on = std::getenv("GUFO_PAGED_KV");
      on != nullptr && *on != '\0' && std::string_view(on) != "0") {
    settings.enabled = true;
  }
  if (const char* kib = std::getenv("GUFO_PAGED_KV_CHUNK_KIB");
      kib != nullptr) {
    const long value = std::strtol(kib, nullptr, 10);
    if (value > 0) {
      settings.chunk_bytes = static_cast<std::size_t>(value) << 10;
    }
  }
  if (const char* rows = std::getenv("GUFO_PAGED_KV_RESERVE_TOKENS");
      rows != nullptr) {
    const long value = std::strtol(rows, nullptr, 10);
    if (value > 0) {
      settings.reserve_rows = static_cast<std::uint32_t>(
          std::min<long>(value, std::numeric_limits<std::int32_t>::max()));
    }
  }
  if (const char* rows = std::getenv("GUFO_PAGED_KV_DECODE_RESERVE");
      rows != nullptr) {
    char* end = nullptr;
    const long value = std::strtol(rows, &end, 10);
    if (end != rows && value >= 0) {
      settings.decode_reserve_rows = static_cast<std::uint32_t>(
          std::min<long>(value, std::numeric_limits<std::int32_t>::max()));
    }
  }
  if (const char* rc = std::getenv("GUFO_PAGED_KV_RECLAIM");
      rc != nullptr && std::string_view(rc) == "0") {
    settings.reclaim = false;
  }
  if (const char* mib = std::getenv("GUFO_PAGED_KV_FLOOR_MIB");
      mib != nullptr) {
    char* end = nullptr;
    const long value = std::strtol(mib, &end, 10);
    if (end != mib && value >= 0) {
      settings.floor_bytes = static_cast<std::size_t>(value) << 20;
    }
  }
  if (const char* mib = std::getenv("GUFO_PAGED_KV_HOST_MARGIN_MIB");
      mib != nullptr) {
    char* end = nullptr;
    const long value = std::strtol(mib, &end, 10);
    if (end != mib && value >= 0) {
      settings.host_margin_bytes = static_cast<std::size_t>(value) << 20;
    }
  }
  if (const char* mib = std::getenv("GUFO_PAGED_KV_POOL_MIB"); mib != nullptr) {
    char* end = nullptr;
    const long value = std::strtol(mib, &end, 10);
    if (end != mib && value >= 0) {
      settings.pool_bytes = static_cast<std::size_t>(value) << 20;
    }
  }
  return settings;
}

const LazyBufferSettings& LazyBufferSettings::Active() {
  static const LazyBufferSettings settings = [] {
    auto s = FromEnvironment();
    if (s.enabled) {
      int device = 0;
      if (hipGetDevice(&device) != hipSuccess ||
          !LazyBuffersSupported(device)) {
        (void)hipGetLastError();
        std::fprintf(stderr,
                     "gufo: GUFO_PAGED_KV is set but the device has no "
                     "virtual memory management; using contiguous KV\n");
        s.enabled = false;
      } else {
        std::fprintf(stderr,
                     "gufo: paged KV on (page %zu KiB, admission reserve %u "
                     "tokens)\n",
                     s.chunk_bytes >> 10, s.reserve_rows);
        if (s.pool_bytes != 0) {
          FillPool(s, device);
        }
      }
    }
    return s;
  }();
  return settings;
}

std::size_t LazyBufferPoolBytes() noexcept {
  auto& pool = Pool();
  const std::lock_guard lock(pool.mutex);
  return pool.free.size() * pool.chunk;
}

bool LazyBuffersSupported(int device) noexcept {
  int supported = 0;
  if (hipDeviceGetAttribute(&supported,
                            hipDeviceAttributeVirtualMemoryManagementSupported,
                            device) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return supported != 0;
}

std::unique_ptr<LazyBuffer> LazyBuffer::Create(std::size_t capacity_bytes,
                                               std::size_t chunk_bytes,
                                               std::string* error) {
  int device = 0;
  if (const auto status = hipGetDevice(&device); status != hipSuccess) {
    SetError(error, "hipGetDevice", status);
    return nullptr;
  }
  if (!LazyBuffersSupported(device)) {
    if (error != nullptr) {
      *error = "the device does not support virtual memory management";
    }
    return nullptr;
  }
  const auto prop = Properties(device);
  std::size_t granularity = 0;
  if (const auto status = hipMemGetAllocationGranularity(
          &granularity, &prop, hipMemAllocationGranularityMinimum);
      status != hipSuccess || granularity == 0) {
    SetError(error, "hipMemGetAllocationGranularity", status);
    return nullptr;
  }
  const std::size_t chunk =
      RoundUp(chunk_bytes == 0 ? kDefaultChunkBytes : chunk_bytes, granularity);
  const std::size_t capacity =
      RoundUp(std::max<std::size_t>(1, capacity_bytes), chunk);
  std::unique_ptr<LazyBuffer> buffer(new LazyBuffer);
  buffer->device_ = device;
  buffer->chunk_ = chunk;
  buffer->capacity_ = capacity;
  if (const auto status =
          hipMemAddressReserve(&buffer->base_, capacity, 0, nullptr, 0);
      status != hipSuccess) {
    SetError(error, "hipMemAddressReserve", status);
    buffer->base_ = nullptr;
    return nullptr;
  }
  buffer->handles_.reserve(std::min<std::size_t>(capacity / chunk, 4096));
  return buffer;
}

bool LazyBuffer::EnsureMapped(std::size_t bytes, hipStream_t stream,
                              std::string* error) {
  const std::size_t want_chunks =
      (std::min(bytes, capacity_) + chunk_ - 1) / chunk_;
  if (want_chunks <= mapped_chunks_) {
    return true;
  }
  const auto prop = Properties(device_);
  const std::size_t first = mapped_chunks_;
  // Refuse before mapping anything if the pool would drop below the floor.
  {
    // Pages from the pool are already this process's memory: only the rest
    // must come from the host.
    const std::size_t pooled =
        std::min(PooledChunks(chunk_), want_chunks - first);
    const std::size_t needed = (want_chunks - first - pooled) * chunk_;
    const std::size_t floor = LazyBufferSettings::Active().floor_bytes;
    // The same reading the admission checks use. On a Windows iGPU the device
    // heap reads 0 free once the weights are loaded, so HIP's figure alone
    // would refuse every page; the OS video-memory budget left (capped by the
    // host RAM available) is used there. Elsewhere it is HIP's figure.
    const auto memory = QueryAdmissionMemory(kSnapshotHostMarginBytes);
    std::size_t free_bytes =
        memory.has_value() ? static_cast<std::size_t>(memory->free_bytes) : 0;
    // Without an OS video-memory budget (Linux) the figure above is HIP's
    // device pool, which on an integrated GPU overstates what the host has
    // left. Count only the host RAM available beyond the margin.
    bool host_limited = false;
    const std::size_t host_margin =
        LazyBufferSettings::Active().host_margin_bytes;
    if (memory.has_value() && !memory->local.has_value() && host_margin != 0) {
      int integrated = 0;
      if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                                device_) == hipSuccess &&
          integrated == 1) {
        if (const auto host = platform::QueryHostMemory()) {
          const std::uint64_t left = host->available_bytes > host_margin
                                         ? host->available_bytes - host_margin
                                         : 0;
          if (left < free_bytes) {
            free_bytes = static_cast<std::size_t>(left);
            host_limited = true;
          }
        }
      }
      (void)hipGetLastError();
    }
    if (memory.has_value() && needed != 0 &&
        (free_bytes < needed || free_bytes - needed < floor)) {
      if (error != nullptr) {
        *error = "only " + std::to_string(free_bytes >> 20) +
                 (host_limited ? " MiB of host memory is available beyond the "
                                 "margin, and a page needs "
                               : " MiB of device memory is free, and a page "
                                 "needs ") +
                 std::to_string(needed >> 20) + " MiB above the " +
                 std::to_string(floor >> 20) + " MiB floor";
      }
      return false;
    }
    (void)hipGetLastError();
  }
  for (std::size_t i = first; i < want_chunks; ++i) {
    hipMemGenericAllocationHandle_t handle{};
    std::vector<hipMemGenericAllocationHandle_t> pooled_page;
    auto status = hipSuccess;
    if (TakePooled(chunk_, 1, pooled_page) == 1) {
      handle = pooled_page.front();
    } else {
      status = hipMemCreate(&handle, chunk_, &prop, 0);
    }
    if (status == hipSuccess) {
      status = hipMemMap(static_cast<char*>(base_) + i * chunk_, chunk_, 0,
                         handle, 0);
      if (status != hipSuccess) {
        (void)hipMemRelease(handle);
      }
    }
    if (status != hipSuccess) {
      (void)hipGetLastError();
      SetError(error, "mapping a KV page", status);
      Trim(first * chunk_);
      return false;
    }
    handles_.push_back(handle);
    mapped_chunks_ = i + 1;
  }
  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  auto* begin = static_cast<char*>(base_) + first * chunk_;
  const std::size_t span = (want_chunks - first) * chunk_;
  if (const auto status = hipMemSetAccess(begin, span, &access, 1);
      status != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "hipMemSetAccess", status);
    Trim(first * chunk_);
    return false;
  }
  // Fresh pages are not guaranteed to be zero; a contiguous allocation
  // would have been cleared up front, and kernels may read ahead of the
  // written rows.
  if (const auto status = hipMemsetAsync(begin, 0, span, stream);
      status != hipSuccess) {
    (void)hipGetLastError();
    SetError(error, "clearing a KV page", status);
    Trim(first * chunk_);
    return false;
  }
  return true;
}

void LazyBuffer::Trim(std::size_t bytes) noexcept {
  const std::size_t keep = (std::min(bytes, capacity_) + chunk_ - 1) / chunk_;
  while (mapped_chunks_ > keep) {
    --mapped_chunks_;
    (void)hipMemUnmap(static_cast<char*>(base_) + mapped_chunks_ * chunk_,
                      chunk_);
    if (!GivePooled(chunk_, handles_.back())) {
      (void)hipMemRelease(handles_.back());
    }
    handles_.pop_back();
  }
}

LazyBuffer::~LazyBuffer() {
  if (base_ == nullptr) {
    return;
  }
  if (mapped_chunks_ != 0) {
    // hipFree orders itself after queued work; unmapping does not.
    (void)hipDeviceSynchronize();
    Trim(0);
  }
  (void)hipMemAddressFree(base_, capacity_);
}

}  // namespace gufo::hip
#endif  // ENGINE_ENABLE_HIP
