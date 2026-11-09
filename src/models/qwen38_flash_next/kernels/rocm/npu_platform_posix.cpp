#include <fcntl.h>
#include <unistd.h>

#include <sys/mman.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

#include "src/models/qwen38_flash_next/kernels/rocm/npu_platform.hpp"

namespace gufo::models::qwen38_flash_next::rocm::npu_platform {
namespace {
class FdTrace final : public TraceSink {
public:
  explicit FdTrace(int fd) : fd_(fd) {}
  ~FdTrace() override { close(fd_); }
  void Write(const char* line, std::size_t bytes) noexcept override {
    (void)!write(fd_, line, bytes);
  }

private:
  int fd_;
};
}  // namespace

bool EnsureRuntime(std::string* /*error*/) {
  return true;  // libxrt is linked directly
}

bool SupportsHostPointerImport() noexcept {
  return true;
}

namespace {
// Locks every "/dev/zero" mapping not locked yet; returns the new bytes.
std::size_t LockNewStagingMappings(std::map<unsigned long, unsigned long>& done) {
  std::FILE* maps = std::fopen("/proc/self/maps", "r");
  if (maps == nullptr)
    return 0;
  std::size_t locked = 0;
  char line[512];
  while (std::fgets(line, sizeof line, maps) != nullptr) {
    if (std::strstr(line, "/dev/zero") == nullptr)
      continue;
    unsigned long begin = 0, end = 0;
    if (std::sscanf(line, "%lx-%lx", &begin, &end) != 2 || end <= begin)
      continue;
    const auto seen = done.find(begin);
    if (seen != done.end() && seen->second == end)
      continue;
    // Refused (memlock limit) is not an error: the mapping stays movable.
    if (mlock(reinterpret_cast<void*>(begin), end - begin) == 0) {
      locked += end - begin;
      done[begin] = end;
    }
  }
  std::fclose(maps);
  return locked;
}

// The XRT runtime keeps creating buffers while the server runs, so new
// mappings are locked as they appear.
struct StagingLocker {
  std::mutex mutex;
  std::map<unsigned long, unsigned long> done;
  std::jthread worker;
};
StagingLocker& Locker() {
  static StagingLocker locker;
  return locker;
}
}  // namespace

std::size_t LockStagingPages() noexcept {
  if (const char* off = std::getenv("GUFO_NPU_MLOCK");
      off != nullptr && std::strcmp(off, "0") == 0)
    return 0;
  try {
    auto& locker = Locker();
    const std::lock_guard lock(locker.mutex);
    const auto locked = LockNewStagingMappings(locker.done);
    if (!locker.worker.joinable()) {
      locker.worker = std::jthread([&locker](std::stop_token stop) {
        std::mutex wait_mutex;
        std::condition_variable_any wake;
        std::unique_lock wait_lock(wait_mutex);
        while (!stop.stop_requested()) {
          wake.wait_for(wait_lock, stop, std::chrono::seconds(3),
                        [] { return false; });
          if (stop.stop_requested())
            return;
          const std::lock_guard lock(locker.mutex);
          (void)LockNewStagingMappings(locker.done);
        }
      });
    }
    return locked;
  } catch (...) {
    return 0;
  }
}

std::unique_ptr<TraceSink> OpenTrace(const char* path) {
  if (path == nullptr || path[0] == '\0')
    return nullptr;
  const int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_DSYNC, 0644);
  if (fd < 0)
    return nullptr;
  return std::make_unique<FdTrace>(fd);
}

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform
