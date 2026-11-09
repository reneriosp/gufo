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
/// pointer (userptr) with no copy. True on Linux (the amdxdna driver) and on
/// Windows (verified on the pinned runtime). GUFO_NPU_ISOLATE=1 selects
/// NPU-only private buffers and copies instead. GUFO_NPU_HOST_POINTER=1 forces
/// the import where a platform reports it unsupported.
[[nodiscard]] bool SupportsHostPointerImport() noexcept;

/// Locks the process's NPU staging pages (the shared "/dev/zero" mappings the
/// XRT runtime creates for its buffers) in memory and returns how many bytes
/// were locked. The kernel's memory compaction otherwise tries to move them on
/// every large GPU page allocation; each attempt flushes the IOMMU for this
/// process and then fails because the NPU has them pinned, which cut GPU page
/// allocation to ~20-30 MiB/s. With vm.compact_unevictable_allowed=0 compaction
/// skips locked pages. Does nothing on platforms without this problem.
std::size_t LockStagingPages() noexcept;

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
