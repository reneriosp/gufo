// Policy for loading the XRT runtime on Windows, adapted from
// haloforge-labs/bubo src/npu/xrt_runtime.hpp (MIT, Copyright (c) 2026 gufo
// contributors). The decision logic is platform neutral so a CPU test can
// drive it with a fake runtime; only the loader itself (npu_platform_windows
// .cpp) needs Windows APIs.
#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_XRT_RUNTIME_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_XRT_RUNTIME_HPP_

#include <array>
#include <filesystem>
#include <string>

namespace gufo::models::qwen38_flash_next::rocm::npu_platform {

/// What the loader found for the runtime DLL.
struct RuntimeIdentity {
  std::filesystem::path path;
  std::string sha256;
  std::array<unsigned, 4> file_version;
};

namespace detail {
/// The OS operations the policy needs. CPU tests replace these, never the XRT
/// class layouts.
class RuntimeOperations {
public:
  virtual ~RuntimeOperations() = default;
  virtual RuntimeIdentity Inspect() = 0;
  virtual void Load(const std::filesystem::path& path) = 0;
  virtual std::array<unsigned, 5> Versions() = 0;
};

/// Inspects, checks the pinned identity, loads, then checks the XRT version
/// the loaded runtime reports. Throws std::runtime_error naming the check that
/// failed; nothing is loaded unless every check before the load passed.
void ValidateAndLoad(RuntimeOperations& operations);
}  // namespace detail

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_NPU_XRT_RUNTIME_HPP_
