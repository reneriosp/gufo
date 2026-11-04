// The operating-system seam of the NPU engine (npu_gemm.cpp). Everything else
// in the engine is the XRT C++ API, which is the same on Linux and Windows.
// One implementation file per OS: npu_platform_posix.cpp and
// npu_platform_windows.cpp.
#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_PLATFORM_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_PLATFORM_HPP_

#include <cstddef>
#include <memory>
#include <string>

namespace gufo::models::qwen38_flash_next::rocm::npu_platform {

/// Makes the XRT runtime usable. Call before the first XRT API, including
/// constructing a device. Linux links XRT directly and returns true. Windows
/// verifies a pinned runtime DLL and loads that exact file (see
/// npu_xrt_runtime_policy.cpp); on a mismatch it returns false with `error`
/// naming the check, and the NPU stays off. Safe to call more than once.
[[nodiscard]] bool EnsureRuntime(std::string* error);

/// Whether a GPU-visible host buffer can be imported by the NPU as a host
/// pointer (userptr) with no copy. True on Linux (the amdxdna driver). False
/// on Windows, where the runtime's support is untested: the engine then uses
/// NPU-only private buffers and copies, which is what GUFO_NPU_ISOLATE selects
/// on Linux. GUFO_NPU_HOST_POINTER=1 forces the import for experiments.
[[nodiscard]] bool SupportsHostPointerImport() noexcept;

/// A durable one-line-at-a-time log for GUFO_NPU_TRACE: each line is written
/// through the file system cache so the last line survives a hang or freeze.
class TraceSink {
public:
  virtual ~TraceSink() = default;
  virtual void Write(const char* line, std::size_t bytes) noexcept = 0;
};

/// Opens `path` for appending; null when `path` is null or empty or the file
/// cannot be opened.
[[nodiscard]] std::unique_ptr<TraceSink> OpenTrace(const char* path);

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_PLATFORM_HPP_
