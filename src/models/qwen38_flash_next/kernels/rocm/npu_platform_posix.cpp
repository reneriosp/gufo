#include <fcntl.h>
#include <unistd.h>

#include <cstdlib>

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

std::unique_ptr<TraceSink> OpenTrace(const char* path) {
  if (path == nullptr || path[0] == '\0')
    return nullptr;
  const int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_DSYNC, 0644);
  if (fd < 0)
    return nullptr;
  return std::make_unique<FdTrace>(fd);
}

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform
