// Adapted from haloforge-labs/bubo src/npu/xrt_runtime_policy.cpp (MIT,
// Copyright (c) 2026 gufo contributors).
#include <stdexcept>

#include "src/models/qwen38_flash_next/kernels/rocm/npu_xrt_runtime.hpp"

namespace gufo::models::qwen38_flash_next::rocm::npu_platform::detail {

// The runtime this was developed and tested against: XRT file version
// 32.0.20102.3931 (Windows 11 build 26200, NPU driver 32.0.20102.3930). A
// different runtime is refused rather than guessed at. The build/code numbers
// are unsigned integers, not a Git hash. No device API belongs in this
// loading boundary.
void ValidateAndLoad(RuntimeOperations& operations) {
  const auto identity = operations.Inspect();
  if (!identity.path.is_absolute() ||
      identity.path.filename() != "xrt_coreutil.dll") {
    throw std::runtime_error("NPU XRT requires an absolute runtime DLL path");
  }
  if (identity.sha256 !=
      "04a26d37c6e0c713491ad0bfae74ce74ea94c74136d2aa056333616dac6c3a44") {
    throw std::runtime_error("NPU XRT DLL SHA256 mismatch");
  }
  if (identity.file_version != std::array<unsigned, 4>{32, 0, 20102, 3931}) {
    throw std::runtime_error("NPU XRT DLL file version mismatch");
  }
  operations.Load(identity.path);
  if (operations.Versions() !=
      std::array<unsigned, 5>{2, 21, 0, 8679, 131093}) {
    throw std::runtime_error("NPU XRT five-function version mismatch");
  }
}

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform::detail
