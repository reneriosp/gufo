// LazyBuffer (demand-paged device memory): mapping, zeroing, contiguity across
// chunks, trimming, repeated create/destroy, and the free-memory floor.
// Needs a device with virtual memory management; exits 77 (skip) without one.
// `lazy_buffer_test floor` runs only the floor-refusal check.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/hip/lazy_buffer.hpp"

using gufo::hip::LazyBuffer;
using gufo::hip::LazyBuffersSupported;

namespace {
constexpr std::size_t kMiB = std::size_t{1} << 20;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    std::exit(1);
  }
}

std::size_t FreeBytes() {
  std::size_t free_bytes = 0, total = 0;
  Expect(hipMemGetInfo(&free_bytes, &total) == hipSuccess, "hipMemGetInfo");
  return free_bytes;
}

std::vector<std::uint8_t> Read(const void* device, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  Expect(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost) ==
             hipSuccess,
         "copy back");
  return host;
}

void Write(void* device, const std::vector<std::uint8_t>& host) {
  Expect(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice) ==
             hipSuccess,
         "copy in");
}

bool AllZero(const std::vector<std::uint8_t>& v) {
  for (auto b : v)
    if (b)
      return false;
  return true;
}

void MapAndKeep() {
  std::string error;
  auto buffer = LazyBuffer::Create(64 * kMiB, 2 * kMiB, &error);
  Expect(buffer != nullptr, error.c_str());
  Expect(buffer->data() != nullptr && buffer->mapped() == 0,
         "starts with nothing mapped");
  Expect(buffer->capacity() == 64 * kMiB, "capacity");

  // Growth rounds up to whole chunks and the pages come zeroed.
  Expect(buffer->EnsureMapped(3 * kMiB, nullptr, &error), error.c_str());
  Expect(buffer->mapped() == 4 * kMiB, "3 MiB maps two 2 MiB chunks");
  Expect(hipDeviceSynchronize() == hipSuccess, "sync");
  Expect(AllZero(Read(buffer->data(), 4 * kMiB)), "fresh pages are zero");

  // Data written across the chunk boundary with one copy survives growth.
  std::vector<std::uint8_t> pattern(3 * kMiB);
  for (std::size_t i = 0; i < pattern.size(); ++i)
    pattern[i] = static_cast<std::uint8_t>(i * 31 + 7);
  Write(static_cast<char*>(buffer->data()) + kMiB,
        pattern);  // spans chunk 0 and 1
  Expect(buffer->EnsureMapped(10 * kMiB, nullptr, &error), error.c_str());
  Expect(buffer->mapped() == 10 * kMiB, "grew to five chunks");
  Expect(hipDeviceSynchronize() == hipSuccess, "sync");
  Expect(Read(static_cast<char*>(buffer->data()) + kMiB, pattern.size()) ==
             pattern,
         "data written before growth is intact and contiguous across chunks");
  Expect(AllZero(Read(static_cast<char*>(buffer->data()) + 4 * kMiB, 6 * kMiB)),
         "pages added by growth are zero");

  // Asking for no more than is mapped changes nothing; asking for more than
  // the capacity clamps to it.
  Expect(buffer->EnsureMapped(kMiB, nullptr, &error) &&
             buffer->mapped() == 10 * kMiB,
         "shrinking request is a no-op");
  Expect(buffer->EnsureMapped(std::size_t{1} << 40, nullptr, &error),
         error.c_str());
  Expect(buffer->mapped() == 64 * kMiB, "clamped to capacity");

  // Trim keeps whole chunks that still hold bytes below the limit.
  const auto free_before = FreeBytes();
  Expect(hipDeviceSynchronize() == hipSuccess, "sync before trim");
  buffer->Trim(9 * kMiB);
  Expect(buffer->mapped() == 10 * kMiB, "trim to 9 MiB keeps five chunks");
  buffer->Trim(0);
  Expect(buffer->mapped() == 0, "trim to zero unmaps everything");
  const auto free_after = FreeBytes();
  std::printf("trim returned %zu MiB to the device (expected about 64)\n",
              (free_after > free_before ? free_after - free_before : 0) / kMiB);
  Expect(free_after + 8 * kMiB >= free_before,
         "trimming does not consume memory");

  // The range can be backed again after a trim, and is zero again.
  Expect(buffer->EnsureMapped(4 * kMiB, nullptr, &error), error.c_str());
  Expect(hipDeviceSynchronize() == hipSuccess, "sync");
  Expect(AllZero(Read(buffer->data(), 4 * kMiB)),
         "re-mapped pages are zero, not stale");
}

void CreateDestroyReturnsMemory() {
  const auto start = FreeBytes();
  for (int i = 0; i < 25; ++i) {
    std::string error;
    auto buffer = LazyBuffer::Create(256 * kMiB, 2 * kMiB, &error);
    Expect(buffer != nullptr, error.c_str());
    Expect(buffer->EnsureMapped(32 * kMiB, nullptr, &error), error.c_str());
  }
  Expect(hipDeviceSynchronize() == hipSuccess, "sync");
  const auto end = FreeBytes();
  std::printf("after 25 create/destroy cycles of 32 MiB: free %zu -> %zu MiB\n",
              start / kMiB, end / kMiB);
  // 25 leaked mappings would be 800 MiB; allow slack for other processes.
  Expect(end + 256 * kMiB >= start, "destroying a buffer returns its pages");
}

void FloorRefusesBeforeMapping() {
  // GUFO_PAGED_KV_FLOOR_MIB was set absurdly high before the first read.
  std::string error;
  auto buffer = LazyBuffer::Create(64 * kMiB, 2 * kMiB, &error);
  Expect(buffer != nullptr, error.c_str());
  Expect(!buffer->EnsureMapped(4 * kMiB, nullptr, &error),
         "mapping below the floor is refused");
  Expect(error.find("floor") != std::string::npos, "the error names the floor");
  Expect(buffer->mapped() == 0, "nothing was mapped by the refused request");
}
}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0 ||
      !LazyBuffersSupported(0)) {
    std::puts("no device with virtual memory management; skipping");
    return 77;
  }
  const bool floor_only = argc > 1 && std::strcmp(argv[1], "floor") == 0;
  // The settings are read once, so choose the floor before anything touches
  // them.
  setenv("GUFO_PAGED_KV_FLOOR_MIB", floor_only ? "100000000" : "0", 1);
  if (floor_only) {
    FloorRefusesBeforeMapping();
  } else {
    MapAndKeep();
    CreateDestroyReturnsMemory();
  }
  std::puts("lazy buffer tests passed");
  return 0;
}
